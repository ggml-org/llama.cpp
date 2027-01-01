#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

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

namespace {

static ggml_backend_buffer_t resolve_tensor_buffer(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    const ggml_tensor * base = t;
    while (base->view_src) {
        base = base->view_src;
    }
    return base->buffer;
}

static bool is_direct_cpu_tensor(const ggml_tensor * t) {
    if (!t || !t->data || !ggml_is_contiguous(t)) {
        return false;
    }
    ggml_backend_buffer_t buf = resolve_tensor_buffer(t);
    if (!buf) {
        return false;
    }
    return ggml_backend_buffer_get_type(buf) == ggml_backend_cpu_buffer_type()
        && ggml_backend_buffer_is_host(buf);
}

static bool validate_1d_bounds(const ggml_tensor * tensor, size_t dst_offset, size_t nbytes) {
    if (!tensor || !tensor->data || !resolve_tensor_buffer(tensor)) {
        return false;
    }
    const size_t t_bytes = ggml_nbytes(tensor);
    return dst_offset <= t_bytes && nbytes <= t_bytes - dst_offset;
}

static bool validate_2d_bounds(
        const ggml_tensor * tensor,
        size_t dst_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        size_t * out_span = nullptr) {
    if (!tensor || !tensor->data || !resolve_tensor_buffer(tensor)) {
        return false;
    }
    if (n_copies > 1u) {
        if (stride_tensor < row_bytes || (n_copies - 1u) > std::numeric_limits<size_t>::max() / stride_tensor) {
            return false;
        }
    }
    const size_t lead_span = (n_copies > 1u) ? ((n_copies - 1u) * stride_tensor) : 0u;
    if (lead_span > std::numeric_limits<size_t>::max() - row_bytes) {
        return false;
    }
    const size_t span_bytes = lead_span + row_bytes;
    const size_t t_bytes    = ggml_nbytes(tensor);
    if (dst_offset > t_bytes || span_bytes > t_bytes - dst_offset) {
        return false;
    }
    if (out_span) {
        *out_span = span_bytes;
    }
    return true;
}

static bool validate_src_addr_range(const void * src, size_t span) {
    if (!src) {
        return false;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(src);
    return span <= std::numeric_limits<uintptr_t>::max() - lo;
}

static bool validate_2d_src_span(
        const void * src,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_data,
        size_t & out_span) {
    if (!src) {
        return false;
    }
    if (n_copies <= 1u || stride_data == 0u) {
        out_span = row_bytes;
        return validate_src_addr_range(src, out_span);
    }
    if ((n_copies - 1u) > std::numeric_limits<size_t>::max() / stride_data) {
        return false;
    }
    const size_t lead = (n_copies - 1u) * stride_data;
    if (lead > std::numeric_limits<size_t>::max() - row_bytes) {
        return false;
    }
    out_span = lead + row_bytes;
    return validate_src_addr_range(src, out_span);
}

struct upload_callback_guard {
    bool & flag;
    explicit upload_callback_guard(bool & f) noexcept : flag(f) { flag = true; }
    ~upload_callback_guard() noexcept { flag = false; }
};

static size_t llama_memory_available_cpus() {
#if defined(__linux__)
#if defined(CPU_COUNT)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int cnt = CPU_COUNT(&set);
        return cnt > 0 ? std::min<size_t>((size_t) cnt, 16u) : 1u;
    }
#if defined(CPU_ALLOC) && defined(CPU_ALLOC_SIZE) && defined(CPU_ZERO_S) && defined(CPU_COUNT_S) && defined(CPU_FREE)
    if (errno == EINVAL) {
        for (size_t ncpus = 2048u; ncpus <= 65536u; ncpus *= 2u) {
            cpu_set_t * dyn = CPU_ALLOC(ncpus);
            if (!dyn) {
                break;
            }
            const size_t sz = CPU_ALLOC_SIZE(ncpus);
            CPU_ZERO_S(sz, dyn);
            const int rc  = sched_getaffinity(0, sz, dyn);
            const int err = errno;
            const int cnt = (rc == 0) ? CPU_COUNT_S(sz, dyn) : 0;
            CPU_FREE(dyn);
            if (rc == 0) {
                return cnt > 0 ? std::min<size_t>((size_t) cnt, 16u) : 1u;
            }
            if (err != EINVAL) {
                break;
            }
        }
    }
#endif
#endif
    // Conservative fallback on Linux affinity-query failure or missing CPU_COUNT macros.
    return 1u;
#else
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const size_t avail = hw_raw > 0u ? (size_t) hw_raw : 1u;
    return std::min<size_t>(avail, 16u);
#endif
}

static size_t saturating_add_size(size_t a, size_t b) {
    return (b > std::numeric_limits<size_t>::max() - a) ? std::numeric_limits<size_t>::max() : (a + b);
}

static constexpr size_t DL_PAR_MIN_BYTES        = 2u * 1024u * 1024u;
static constexpr size_t DL_PAR_SLICE_BYTES      = 1u * 1024u * 1024u;
static constexpr size_t DL_PAR_BYTES_PER_WORKER = 1u * 1024u * 1024u;

static size_t compute_download_slice_count(size_t batch_bytes, size_t op_bytes, size_t n_rows, size_t hw) {
    if (batch_bytes < DL_PAR_MIN_BYTES || hw <= 1u || n_rows <= 1u || op_bytes <= DL_PAR_SLICE_BYTES) {
        return 1u;
    }
    const size_t raw_slices = (op_bytes - 1u) / DL_PAR_SLICE_BYTES + 1u;
    return std::max<size_t>(1u, std::min(n_rows, raw_slices));
}

template <typename Vec>
static bool ensure_geometric_capacity(Vec & v) {
    if (v.size() < v.capacity()) {
        return true;
    }
    const size_t cur_cap = v.capacity();
    size_t new_cap = 16u;
    if (cur_cap > 0u) {
        if (cur_cap > std::numeric_limits<size_t>::max() / 2u) {
            if (cur_cap == std::numeric_limits<size_t>::max()) {
                return false;
            }
            new_cap = cur_cap + 1u;
        } else {
            new_cap = cur_cap * 2u;
        }
    }
    try {
        v.reserve(new_cap);
        return true;
    } catch (...) {
        return false;
    }
}

struct staging_trim_guard {
    std::vector<uint8_t> & buf;
    size_t                 max_keep;
    ~staging_trim_guard() noexcept {
        if (buf.capacity() > max_keep) {
            std::vector<uint8_t>().swap(buf);
        }
    }
};

static bool resize_exact_staging(std::vector<uint8_t> & buf, size_t needed) {
    try {
        if (needed > buf.capacity()) {
            // Release the smaller buffer first and reserve exact capacity so std::vector::resize()
            // never triggers 2x geometric overshoot above max(DEFAULT_BUF_BYTES, row_bytes).
            std::vector<uint8_t>().swap(buf);
            buf.reserve(needed);
        }
        buf.resize(needed);
        return true;
    } catch (...) {
        return false;
    }
}

static size_t tensor_elem_align(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
            return std::max(alignof(float), alignof(uint32_t));
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
            return alignof(ggml_fp16_t);
        default:
            return alignof(std::max_align_t);
    }
}

static bool byte_ranges_disjoint(const void * a, size_t a_len, const void * b, size_t b_len) {
    if (a_len == 0u || b_len == 0u) {
        return true;
    }
    const uintptr_t a_lo = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b);
    if (a_lo > std::numeric_limits<uintptr_t>::max() - a_len ||
        b_lo > std::numeric_limits<uintptr_t>::max() - b_len) {
        return false;
    }
    return (a_lo + a_len <= b_lo) || (b_lo + b_len <= a_lo);
}

static void parallel_memcpy_disjoint(
        uint8_t * dst,
        const uint8_t * src,
        size_t nbytes,
        size_t min_parallel_bytes,
        size_t chunk_bytes) {
    if (nbytes == 0u) {
        return;
    }
    if (nbytes < min_parallel_bytes || chunk_bytes == 0u || !byte_ranges_disjoint(dst, nbytes, src, nbytes)) {
        std::memmove(dst, src, nbytes);
        return;
    }
    const size_t n_chunks = (nbytes + chunk_bytes - 1u) / chunk_bytes;
    llama_memory_parallel_for(
            n_chunks,
            nbytes,
            min_parallel_bytes,
            [&](size_t ci) -> bool {
                const size_t off = ci * chunk_bytes;
                const size_t len = std::min(chunk_bytes, nbytes - off);
                std::memcpy(dst + off, src + off, len);
                return true;
            },
            nullptr,
            chunk_bytes);
}

} // namespace

//
// llama_pinned_upload_ring
//

llama_pinned_upload_ring::~llama_pinned_upload_ring() noexcept {
    abort_and_sync();
    for (auto & [dev, ring] : rings) {
        if (!ring || (!ring->sync_failed && !ring->touched)) {
            continue;
        }
        bool any_unconfirmed = false;
        for (size_t i = 0u; i < NUM_SLOTS; ++i) {
            auto & slot = ring->slots[i];
            if (slot.in_flight || slot.used > 0u) {
                // Intentionally release unconfirmed pinned staging memory (and live event) rather than
                // freeing host memory out from under potentially active device DMA.
                (void) slot.buf.release();
                slot.ptr = nullptr;
                slot.cap = 0u;
                if (slot.in_flight) {
                    (void) slot.ev.release();
                }
                any_unconfirmed = true;
            }
        }
        if (any_unconfirmed || ring->touched) {
            (void) ring->backend.release();
        }
    }
}

void llama_pinned_upload_ring::reset_batch_stats() {
    if (in_callback) {
        return;
    }
    batch_sync_count          = 0;
    batch_async_transfers     = 0;
    batch_sync_transfers      = 0;
    batch_direct_pinned_tiles = 0;
}

void llama_pinned_upload_ring::sync_ring(device_ring & ring) {
    if (!ring.touched && !ring.sync_failed) {
        return;
    }
    ring.sync_failed = true;
    ggml_backend_synchronize(ring.backend.get());
    ++batch_sync_count;
    for (size_t i = 0u; i < NUM_SLOTS; ++i) {
        if (ring.slots[i].in_flight && ring.slots[i].ev) {
            // Explicitly synchronize recorded events so backends like Vulkan recycle submitted events.
            ggml_backend_event_synchronize(ring.slots[i].ev.get());
        }
        ring.slots[i].used      = 0u;
        ring.slots[i].in_flight = false;
    }
    ring.cur         = 0u;
    ring.touched     = false;
    ring.sync_failed = false;
}

bool llama_pinned_upload_ring::has_pinned_ring_for(ggml_tensor * tensor) {
    if (in_callback) {
        return false;
    }
    return resolve_ring(tensor) != nullptr;
}

size_t llama_pinned_upload_ring::slot_capacity_for(ggml_tensor * tensor) {
    if (in_callback) {
        return 0u;
    }
    device_ring * ring = resolve_ring(tensor);
    return ring ? ring->slots[0].cap : 0u;
}

bool llama_pinned_upload_ring::has_unconfirmed_dma() const noexcept {
    for (const auto & [dev, ring] : rings) {
        if (ring && (ring->sync_failed || ring->touched)) {
            return true;
        }
    }
    return false;
}

llama_pinned_upload_ring::device_ring * llama_pinned_upload_ring::resolve_ring(ggml_tensor * tensor) {
    ggml_backend_buffer_t buf = resolve_tensor_buffer(tensor);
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
        return (entry->usable && !entry->sync_failed) ? entry.get() : nullptr;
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

    ring_slot tmp[NUM_SLOTS];
    for (size_t i = 0u; i < NUM_SLOTS; ++i) {
        tmp[i].buf.reset(ggml_backend_buft_alloc_buffer(host_buft, DEFAULT_SLOT_BYTES));
        if (!tmp[i].buf || ggml_backend_buffer_get_type(tmp[i].buf.get()) != host_buft) {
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
    for (size_t i = 0u; i < NUM_SLOTS; ++i) {
        entry->slots[i] = std::move(tmp[i]);
    }
    entry->usable = true;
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
    if (new_cap >= ring.failed_grow_floor) {
        // Growth at or above this failure floor already failed (e.g. during Phase 1 prepare); do not retry in Phase 2.
        return false;
    }

    // Synchronize before replacing staging buffers so no in-flight DMA reads freed host memory.
    sync_ring(ring);

    ggml_backend_buffer_ptr new_bufs[NUM_SLOTS];
    uint8_t *               new_ptrs[NUM_SLOTS] = {};
    for (size_t i = 0u; i < NUM_SLOTS; ++i) {
        new_bufs[i].reset(ggml_backend_buft_alloc_buffer(host_buft, new_cap));
        if (!new_bufs[i] || ggml_backend_buffer_get_type(new_bufs[i].get()) != host_buft) {
            ring.failed_grow_floor = std::min(ring.failed_grow_floor, new_cap);
            return false;
        }
        new_ptrs[i] = static_cast<uint8_t *>(ggml_backend_buffer_get_base(new_bufs[i].get()));
        if (!new_ptrs[i]) {
            ring.failed_grow_floor = std::min(ring.failed_grow_floor, new_cap);
            return false;
        }
    }

    for (size_t i = 0u; i < NUM_SLOTS; ++i) {
        ring.slots[i].buf       = std::move(new_bufs[i]);
        ring.slots[i].ptr       = new_ptrs[i];
        ring.slots[i].cap       = new_cap;
        ring.slots[i].used      = 0u;
        ring.slots[i].in_flight = false;
    }
    ring.cur = 0u;
    return true;
}

uint8_t * llama_pinned_upload_ring::acquire_stage(device_ring & ring, size_t nbytes) {
    auto & cur_slot = ring.slots[ring.cur];
    GGML_ASSERT(nbytes <= cur_slot.cap);
    size_t aligned = (cur_slot.used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned > cur_slot.cap || nbytes > cur_slot.cap - aligned) {
        if (cur_slot.used > 0u) {
            ggml_backend_event_record(cur_slot.ev.get(), ring.backend.get());
            cur_slot.in_flight = true;
            ring.cur = (ring.cur + 1u) % NUM_SLOTS;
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
    if (in_callback || nbytes == 0u) {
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
    if (in_callback || nbytes == 0u) {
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
    if (in_callback || row_bytes == 0u || n_copies == 0u) {
        return;
    }
    ggml_backend_tensor_set_2d_async(backend, tensor, staged_ptr, dst_offset, row_bytes, n_copies, stride_tensor, stride_data);
    ++batch_async_transfers;
}

bool llama_pinned_upload_ring::prepare_tiled_upload(ggml_tensor * tensor, size_t row_bytes, size_t n_rows) {
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_rows == 0u) {
        return true;
    }
    if (!tensor || !tensor->data || !resolve_tensor_buffer(tensor) ||
        n_rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return false;
    }
    device_ring * ring = resolve_ring(tensor);
    if (ring && row_bytes <= MAX_SLOT_BYTES) {
        if (ensure_slot_capacity(*ring, row_bytes)) {
            return true;
        }
    }
    if (!ring && is_direct_cpu_tensor(tensor)) {
        const size_t req_align = tensor_elem_align(tensor->type);
        if ((reinterpret_cast<uintptr_t>(tensor->data) % req_align) == 0u && (row_bytes % req_align) == 0u) {
            return true;
        }
    }
    // Upper bound across any sub-run fragmentation (sub_row_bytes <= row_bytes, sub_n_rows <= n_rows).
    const size_t total_bytes   = n_rows * row_bytes;
    const size_t reserve_bytes = std::min(total_bytes, std::max(row_bytes, DEFAULT_SLOT_BYTES));
    try {
        fallback_staging.reserve(reserve_bytes);
    } catch (...) {
        return false;
    }
    return true;
}

bool llama_pinned_upload_ring::upload_1d_tiled(
        ggml_tensor * tensor,
        size_t dst_offset,
        size_t row_bytes,
        size_t n_rows,
        tile_1d_fn_t fill_tile,
        void * ctx) {
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_rows == 0u) {
        return true;
    }
    if (!fill_tile || n_rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return false;
    }
    const size_t total_bytes = n_rows * row_bytes;
    if (!validate_1d_bounds(tensor, dst_offset, total_bytes)) {
        return false;
    }

    device_ring * ring = resolve_ring(tensor);
    if (ring && ensure_slot_capacity(*ring, row_bytes)) {
        const size_t slot_cap      = ring->slots[0].cap;
        const size_t rows_per_tile = std::max<size_t>(1u, slot_cap / row_bytes);
        size_t r0 = 0u;
        while (r0 < n_rows) {
            const size_t rem_rows = n_rows - r0;
            size_t cnt = std::min(rem_rows, rows_per_tile);
            if (rem_rows > rows_per_tile) {
                const auto & cur_slot = ring->slots[ring->cur];
                const size_t aligned  = (cur_slot.used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
                const size_t avail    = aligned < cur_slot.cap ? (cur_slot.cap - aligned) : 0u;
                const size_t fit_rows = avail / row_bytes;
                if (avail >= 2u * 1024u * 1024u && fit_rows > 0u && fit_rows < cnt) {
                    cnt = fit_rows;
                }
            }
            const size_t tile_bytes = cnt * row_bytes;
            uint8_t * dst = acquire_stage(*ring, tile_bytes);
            bool ok = false;
            {
                upload_callback_guard cb_guard(in_callback);
                try {
                    ok = fill_tile(ctx, dst, r0, cnt);
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok) {
                return false;
            }
            ggml_backend_tensor_set_async(ring->backend.get(), tensor, dst, dst_offset + r0 * row_bytes, tile_bytes);
            ++batch_async_transfers;
            ++batch_direct_pinned_tiles;
            r0 += cnt;
        }
        return true;
    }

    if (ring) {
        // Maintain stream ordering before falling back to synchronous tensor_set on the same device.
        sync_ring(*ring);
    }

    if (!ring && is_direct_cpu_tensor(tensor)) {
        auto * dst = static_cast<uint8_t *>(tensor->data) + dst_offset;
        const size_t req_align = tensor_elem_align(tensor->type);
        if ((reinterpret_cast<uintptr_t>(dst) % req_align) == 0u && (row_bytes % req_align) == 0u) {
            bool ok = false;
            {
                upload_callback_guard cb_guard(in_callback);
                try {
                    ok = fill_tile(ctx, dst, 0u, n_rows);
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok) {
                return false;
            }
            ++batch_sync_transfers;
            return true;
        }
    }

    const size_t tile_cap      = std::max(row_bytes, DEFAULT_SLOT_BYTES);
    const size_t rows_per_tile = std::max<size_t>(1u, tile_cap / row_bytes);
    const size_t max_tile_rows = std::min(n_rows, rows_per_tile);
    try {
        fallback_staging.resize(max_tile_rows * row_bytes);
    } catch (...) {
        return false;
    }
    for (size_t r0 = 0u; r0 < n_rows; r0 += rows_per_tile) {
        const size_t cnt        = std::min(rows_per_tile, n_rows - r0);
        const size_t tile_bytes = cnt * row_bytes;
        bool ok = false;
        {
            upload_callback_guard cb_guard(in_callback);
            try {
                ok = fill_tile(ctx, fallback_staging.data(), r0, cnt);
            } catch (...) {
                ok = false;
            }
        }
        if (!ok) {
            return false;
        }
        ggml_backend_tensor_set(tensor, fallback_staging.data(), dst_offset + r0 * row_bytes, tile_bytes);
        ++batch_sync_transfers;
    }
    return true;
}

bool llama_pinned_upload_ring::upload_2d_tiled(
        ggml_tensor * tensor,
        size_t dst_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        tile_2d_fn_t fill_tile,
        void * ctx) {
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_copies == 0u) {
        return true;
    }
    if (!fill_tile || !validate_2d_bounds(tensor, dst_offset, row_bytes, n_copies, stride_tensor)) {
        return false;
    }

    device_ring * ring = resolve_ring(tensor);
    if (ring && ensure_slot_capacity(*ring, row_bytes)) {
        const size_t slot_cap      = ring->slots[0].cap;
        const size_t rows_per_tile = std::max<size_t>(1u, slot_cap / row_bytes);
        size_t r0 = 0u;
        while (r0 < n_copies) {
            const size_t rem_rows = n_copies - r0;
            size_t cnt = std::min(rem_rows, rows_per_tile);
            if (rem_rows > rows_per_tile) {
                const auto & cur_slot = ring->slots[ring->cur];
                const size_t aligned  = (cur_slot.used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
                const size_t avail    = aligned < cur_slot.cap ? (cur_slot.cap - aligned) : 0u;
                const size_t fit_rows = avail / row_bytes;
                if (avail >= 2u * 1024u * 1024u && fit_rows > 0u && fit_rows < cnt) {
                    cnt = fit_rows;
                }
            }
            const size_t tile_bytes = cnt * row_bytes;
            uint8_t * dst = acquire_stage(*ring, tile_bytes);
            bool ok = false;
            {
                upload_callback_guard cb_guard(in_callback);
                try {
                    ok = fill_tile(ctx, dst, row_bytes, r0, cnt);
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok) {
                return false;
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
            ++batch_direct_pinned_tiles;
            r0 += cnt;
        }
        return true;
    }

    if (ring) {
        sync_ring(*ring);
    }

    if (!ring && is_direct_cpu_tensor(tensor)) {
        auto * dst = static_cast<uint8_t *>(tensor->data) + dst_offset;
        const size_t req_align  = tensor_elem_align(tensor->type);
        const size_t cpu_stride = (n_copies > 1u) ? stride_tensor : row_bytes;
        if ((reinterpret_cast<uintptr_t>(dst) % req_align) == 0u &&
            (row_bytes % req_align) == 0u &&
            (cpu_stride % req_align) == 0u) {
            bool ok = false;
            {
                upload_callback_guard cb_guard(in_callback);
                try {
                    ok = fill_tile(ctx, dst, cpu_stride, 0u, n_copies);
                } catch (...) {
                    ok = false;
                }
            }
            if (!ok) {
                return false;
            }
            ++batch_sync_transfers;
            return true;
        }
    }

    const size_t tile_cap      = std::max(row_bytes, DEFAULT_SLOT_BYTES);
    const size_t rows_per_tile = std::max<size_t>(1u, tile_cap / row_bytes);
    const size_t max_tile_rows = std::min(n_copies, rows_per_tile);
    try {
        fallback_staging.resize(max_tile_rows * row_bytes);
    } catch (...) {
        return false;
    }
    for (size_t r0 = 0u; r0 < n_copies; r0 += rows_per_tile) {
        const size_t cnt = std::min(rows_per_tile, n_copies - r0);
        bool ok = false;
        {
            upload_callback_guard cb_guard(in_callback);
            try {
                ok = fill_tile(ctx, fallback_staging.data(), row_bytes, r0, cnt);
            } catch (...) {
                ok = false;
            }
        }
        if (!ok) {
            return false;
        }
        ggml_backend_tensor_set_2d(
                tensor,
                fallback_staging.data(),
                dst_offset + r0 * stride_tensor,
                row_bytes,
                cnt,
                stride_tensor,
                row_bytes);
        ++batch_sync_transfers;
    }
    return true;
}

void llama_pinned_upload_ring::upload_1d(ggml_tensor * tensor, const void * src, size_t dst_offset, size_t nbytes) {
    if (in_callback || nbytes == 0u) {
        return;
    }
    if (!validate_src_addr_range(src, nbytes) || !validate_1d_bounds(tensor, dst_offset, nbytes)) {
        return;
    }
    device_ring * ring = resolve_ring(tensor);
    if (!ring) {
        if (is_direct_cpu_tensor(tensor)) {
            auto * dst = static_cast<uint8_t *>(tensor->data) + dst_offset;
            parallel_memcpy_disjoint(dst, static_cast<const uint8_t *>(src), nbytes, 4u * 1024u * 1024u, 1u * 1024u * 1024u);
            ++batch_sync_transfers;
            return;
        }
        ggml_backend_tensor_set(tensor, src, dst_offset, nbytes);
        ++batch_sync_transfers;
        return;
    }
    const auto * src_u8 = static_cast<const uint8_t *>(src);
    size_t off = 0u;
    while (off < nbytes) {
        const size_t rem = nbytes - off;
        const auto & cur_slot = ring->slots[ring->cur];
        const size_t aligned  = (cur_slot.used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
        const size_t avail    = aligned < cur_slot.cap ? (cur_slot.cap - aligned) : 0u;
        size_t chunk = std::min(rem, cur_slot.cap);
        if (rem > cur_slot.cap && avail >= 2u * 1024u * 1024u && avail < chunk) {
            chunk = avail;
        }
        uint8_t * dst = acquire_stage(*ring, chunk);
        parallel_memcpy_disjoint(dst, src_u8 + off, chunk, 2u * 1024u * 1024u, 1u * 1024u * 1024u);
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
    if (in_callback || row_bytes == 0u || n_copies == 0u) {
        return;
    }
    size_t dst_total_span = 0u;
    size_t src_total_span = 0u;
    if (!validate_2d_bounds(tensor, dst_offset, row_bytes, n_copies, stride_tensor, &dst_total_span) ||
        !validate_2d_src_span(src, row_bytes, n_copies, stride_data, src_total_span)) {
        return;
    }

    device_ring * ring = resolve_ring(tensor);
    if (!ring && is_direct_cpu_tensor(tensor)) {
        auto * dst_base = static_cast<uint8_t *>(tensor->data) + dst_offset;
        const auto * src_base = static_cast<const uint8_t *>(src);
        const size_t total_bytes = n_copies * row_bytes; // safe: <= dst_total_span <= t_bytes
        if (byte_ranges_disjoint(dst_base, dst_total_span, src_base, src_total_span)) {
            if (n_copies == 1u || (stride_tensor == row_bytes && stride_data == row_bytes)) {
                parallel_memcpy_disjoint(dst_base, src_base, total_bytes, 4u * 1024u * 1024u, 1u * 1024u * 1024u);
            } else if (total_bytes >= 4u * 1024u * 1024u) {
                const size_t rows_per_slice = std::max<size_t>(1u, (1u * 1024u * 1024u) / std::max<size_t>(1u, row_bytes));
                const size_t n_slices       = (n_copies + rows_per_slice - 1u) / rows_per_slice;
                llama_memory_parallel_for(
                        n_slices,
                        total_bytes,
                        4u * 1024u * 1024u,
                        [&](size_t si) -> bool {
                            const size_t r0 = si * rows_per_slice;
                            const size_t rc = std::min(rows_per_slice, n_copies - r0);
                            for (size_t r = r0; r < r0 + rc; ++r) {
                                std::memcpy(dst_base + r * stride_tensor, src_base + r * stride_data, row_bytes);
                            }
                            return true;
                        },
                        nullptr,
                        1u * 1024u * 1024u);
            } else {
                for (size_t r = 0u; r < n_copies; ++r) {
                    std::memcpy(dst_base + r * stride_tensor, src_base + r * stride_data, row_bytes);
                }
            }
        } else if (stride_data == 0u) {
            std::vector<uint8_t> row_snap(row_bytes);
            std::memcpy(row_snap.data(), src_base, row_bytes);
            for (size_t r = 0u; r < n_copies; ++r) {
                std::memcpy(dst_base + r * stride_tensor, row_snap.data(), row_bytes);
            }
        } else if (stride_data == stride_tensor) {
            if (reinterpret_cast<uintptr_t>(dst_base) > reinterpret_cast<uintptr_t>(src_base)) {
                for (size_t r = n_copies; r > 0u; --r) {
                    const size_t idx = r - 1u;
                    std::memmove(dst_base + idx * stride_tensor, src_base + idx * stride_data, row_bytes);
                }
            } else {
                for (size_t r = 0u; r < n_copies; ++r) {
                    std::memmove(dst_base + r * stride_tensor, src_base + r * stride_data, row_bytes);
                }
            }
        } else {
            std::vector<uint8_t> packed_snap(total_bytes);
            for (size_t r = 0u; r < n_copies; ++r) {
                std::memcpy(packed_snap.data() + r * row_bytes, src_base + r * stride_data, row_bytes);
            }
            for (size_t r = 0u; r < n_copies; ++r) {
                std::memcpy(dst_base + r * stride_tensor, packed_snap.data() + r * row_bytes, row_bytes);
            }
        }
        ++batch_sync_transfers;
        return;
    }

    if (!ring || !ensure_slot_capacity(*ring, row_bytes)) {
        if (ring) {
            sync_ring(*ring);
        }
        if (n_copies > 1u && stride_data < row_bytes) {
            // Backends such as CUDA/HIP require spitch >= width for 2D copies (rejecting broadcast stride_data == 0
            // or packed overlap stride_data < row_bytes); fall back to safe per-row 1D uploads.
            const auto * src_u8 = static_cast<const uint8_t *>(src);
            for (size_t r = 0u; r < n_copies; ++r) {
                ggml_backend_tensor_set(tensor, src_u8 + r * stride_data, dst_offset + r * stride_tensor, row_bytes);
            }
            batch_sync_transfers += n_copies;
        } else {
            ggml_backend_tensor_set_2d(tensor, src, dst_offset, row_bytes, n_copies, stride_tensor, stride_data);
            ++batch_sync_transfers;
        }
        return;
    }
    const auto * src_u8 = static_cast<const uint8_t *>(src);
    const size_t rows_per_chunk = std::max<size_t>(1u, ring->slots[ring->cur].cap / row_bytes);
    size_t r0 = 0u;
    while (r0 < n_copies) {
        const size_t cnt        = std::min(n_copies - r0, rows_per_chunk);
        const size_t tile_bytes = cnt * row_bytes;
        uint8_t * dst = acquire_stage(*ring, tile_bytes);
        const uint8_t * src_chunk = src_u8 + r0 * stride_data;
        if (cnt == 1u || stride_data == row_bytes) {
            parallel_memcpy_disjoint(dst, src_chunk, tile_bytes, 2u * 1024u * 1024u, 1u * 1024u * 1024u);
        } else {
            const size_t chunk_src_span = (stride_data == 0u) ? row_bytes : ((cnt - 1u) * stride_data + row_bytes);
            const bool disjoint = byte_ranges_disjoint(dst, tile_bytes, src_chunk, chunk_src_span);
            if (tile_bytes >= 2u * 1024u * 1024u && disjoint) {
                const size_t rows_per_slice = std::max<size_t>(1u, (1u * 1024u * 1024u) / std::max<size_t>(1u, row_bytes));
                const size_t n_slices       = (cnt + rows_per_slice - 1u) / rows_per_slice;
                llama_memory_parallel_for(
                        n_slices,
                        tile_bytes,
                        2u * 1024u * 1024u,
                        [&](size_t si) -> bool {
                            const size_t lr0 = si * rows_per_slice;
                            const size_t lrc = std::min(rows_per_slice, cnt - lr0);
                            for (size_t r = lr0; r < lr0 + lrc; ++r) {
                                std::memcpy(dst + r * row_bytes, src_chunk + r * stride_data, row_bytes);
                            }
                            return true;
                        },
                        nullptr,
                        1u * 1024u * 1024u);
            } else {
                for (size_t r = 0u; r < cnt; ++r) {
                    std::memmove(dst + r * row_bytes, src_chunk + r * stride_data, row_bytes);
                }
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
    if (in_callback || nbytes == 0u) {
        return;
    }
    if (!validate_1d_bounds(tensor, dst_offset, nbytes)) {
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
    if (in_callback) {
        return;
    }
    for (auto & [dev, ring] : rings) {
        if (ring && ring->usable && (ring->touched || ring->sync_failed)) {
            sync_ring(*ring);
        }
    }
}

void llama_pinned_upload_ring::abort_and_sync() noexcept {
    if (in_callback) {
        return;
    }
    for (auto & [dev, ring] : rings) {
        if (!ring || !ring->usable || (!ring->touched && !ring->sync_failed)) {
            continue;
        }
        bool backend_ok = false;
        try {
            ggml_backend_synchronize(ring->backend.get());
            backend_ok = true;
        } catch (...) {
            backend_ok = false;
        }
        bool all_ok = backend_ok;
        for (size_t i = 0u; i < NUM_SLOTS; ++i) {
            auto & slot = ring->slots[i];
            if (slot.in_flight) {
                bool event_ok = false;
                if (slot.ev) {
                    try {
                        ggml_backend_event_synchronize(slot.ev.get());
                        event_ok = true;
                    } catch (...) {
                        event_ok = false;
                    }
                }
                if (event_ok) {
                    slot.used      = 0u;
                    slot.in_flight = false;
                } else {
                    all_ok = false;
                }
            } else if (backend_ok) {
                slot.used = 0u;
            }
        }
        if (all_ok) {
            ring->cur         = 0u;
            ring->touched     = false;
            ring->sync_failed = false;
        } else {
            ring->sync_failed = true;
        }
    }
}

//
// llama_pinned_download_ring
//

llama_pinned_download_ring::~llama_pinned_download_ring() noexcept {
    abort_and_sync();
    for (auto & [dev, db] : bufs) {
        if (!db || (!db->sync_failed && !db->touched)) {
            continue;
        }
        // Intentionally release unconfirmed pinned staging memory and backend stream
        // rather than freeing host memory out from under potentially active D2H DMA.
        (void) db->buf.release();
        db->ptr = nullptr;
        db->cap = 0u;
        (void) db->backend.release();
    }
}

void llama_pinned_download_ring::reset_batch_stats() {
    if (in_callback) {
        return;
    }
    batch_sync_count        = 0;
    batch_async_transfers   = 0;
    batch_sync_transfers    = 0;
    batch_flush_max_threads = 0;
    batch_flush_slice_count = 0;
}

bool llama_pinned_download_ring::has_pinned_buf_for(const ggml_tensor * tensor) {
    if (in_callback) {
        return false;
    }
    return resolve_buf(tensor) != nullptr;
}

size_t llama_pinned_download_ring::buf_capacity_for(const ggml_tensor * tensor) {
    if (in_callback) {
        return 0u;
    }
    device_buf * db = resolve_buf(tensor);
    return db ? db->cap : 0u;
}

bool llama_pinned_download_ring::has_unconfirmed_dma() const noexcept {
    for (const auto & [dev, db] : bufs) {
        if (db && (db->sync_failed || db->touched)) {
            return true;
        }
    }
    return false;
}

llama_pinned_download_ring::device_buf * llama_pinned_download_ring::resolve_buf(const ggml_tensor * tensor) {
    ggml_backend_buffer_t buf = resolve_tensor_buffer(tensor);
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
        return (entry->usable && !entry->sync_failed) ? entry.get() : nullptr;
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
    if (!hbuf || ggml_backend_buffer_get_type(hbuf.get()) != host_buft) {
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

bool llama_pinned_download_ring::ensure_capacity(device_buf & db, size_t needed, bool * out_callback_error) {
    if (out_callback_error) {
        *out_callback_error = false;
    }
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
    if (new_cap >= db.failed_grow_floor) {
        return false;
    }
    if (db.touched) {
        if (!flush_device(db)) {
            if (out_callback_error) {
                *out_callback_error = true;
            }
            return false;
        }
    }
    ggml_backend_buffer_ptr hbuf(ggml_backend_buft_alloc_buffer(host_buft, new_cap));
    if (!hbuf || ggml_backend_buffer_get_type(hbuf.get()) != host_buft) {
        db.failed_grow_floor = std::min(db.failed_grow_floor, new_cap);
        return false;
    }
    auto * hptr = static_cast<uint8_t *>(ggml_backend_buffer_get_base(hbuf.get()));
    if (!hptr) {
        db.failed_grow_floor = std::min(db.failed_grow_floor, new_cap);
        return false;
    }
    db.buf  = std::move(hbuf);
    db.ptr  = hptr;
    db.cap  = new_cap;
    db.used = 0u;
    return true;
}

bool llama_pinned_download_ring::reserve_for_tensor(
        const ggml_tensor * tensor,
        size_t total_hint_bytes,
        bool * out_callback_error) {
    if (out_callback_error) {
        *out_callback_error = false;
    }
    if (in_callback) {
        return false;
    }
    device_buf * db = resolve_buf(tensor);
    if (!db) {
        return false;
    }
    return ensure_capacity(*db, std::min(MAX_BUF_BYTES, total_hint_bytes), out_callback_error);
}

bool llama_pinned_download_ring::flush_device(device_buf & db) {
    if (!db.touched && !db.sync_failed) {
        return true;
    }
    db.sync_failed = true;
    ggml_backend_synchronize(db.backend.get());
    ++batch_sync_count;
    db.sync_failed = false;

    db.flush_ops.clear();
    db.flush_ops.swap(db.ops);
    auto & ops = db.flush_ops;

    struct db_reset_guard {
        device_buf & db;
        std::vector<work_slice> & slices;
        ~db_reset_guard() noexcept {
            db.flush_ops.clear();
            if (db.ops.empty() && db.ops.capacity() < db.flush_ops.capacity()) {
                db.ops.swap(db.flush_ops);
            }
            slices.clear();
            db.used    = 0u;
            db.touched = false;
        }
    } reset_guard { db, flush_slices };

    if (ops.empty()) {
        return true;
    }

    size_t total_op_bytes = 0u;
    for (const auto & op : ops) {
        total_op_bytes = saturating_add_size(total_op_bytes, op.nbytes);
    }

    const size_t hw = llama_memory_available_cpus();

    upload_callback_guard cb_guard(in_callback);

    flush_slices.clear();
    bool slices_ready = false;
    try {
        if (flush_slices.capacity() < ops.size()) {
            flush_slices.reserve(ops.size());
        }
        for (size_t k = 0u; k < ops.size(); ++k) {
            const auto & op = ops[k];
            if (!op.legacy_fn && !op.tiled_1d_fn && !op.tiled_2d_fn) {
                continue;
            }
            if (op.legacy_fn || op.n_rows <= 1u) {
                flush_slices.push_back({ k, 0u, op.n_rows });
                continue;
            }
            const size_t n_slices = compute_download_slice_count(total_op_bytes, op.nbytes, op.n_rows, hw);
            if (n_slices <= 1u) {
                flush_slices.push_back({ k, 0u, op.n_rows });
                continue;
            }
            const size_t base = op.n_rows / n_slices;
            const size_t rem  = op.n_rows % n_slices;
            size_t cur_row = 0u;
            for (size_t s = 0u; s < n_slices; ++s) {
                const size_t cnt = base + (s < rem ? 1u : 0u);
                if (cnt > 0u) {
                    flush_slices.push_back({ k, cur_row, cnt });
                    cur_row += cnt;
                }
            }
        }
        slices_ready = true;
    } catch (...) {
        slices_ready = false;
    }

    if (!slices_ready) {
        // OOM building work slices: execute all ops serially in-place with zero extra allocation.
        batch_flush_max_threads = std::max<size_t>(batch_flush_max_threads, 1u);
        batch_flush_slice_count += ops.size();
        for (const auto & op : ops) {
            bool op_ok = true;
            try {
                if (op.legacy_fn) {
                    op_ok = op.legacy_fn(op.ptr);
                } else if (op.is_2d && op.tiled_2d_fn) {
                    op_ok = op.tiled_2d_fn(op.ptr, op.row_bytes, 0u, op.n_rows);
                } else if (op.tiled_1d_fn) {
                    op_ok = op.tiled_1d_fn(op.ptr, 0u, op.n_rows);
                }
            } catch (...) {
                op_ok = false;
            }
            if (!op_ok) {
                return false;
            }
        }
        return true;
    }

    if (flush_slices.empty()) {
        return true;
    }

    const auto & slices = flush_slices;
    size_t threads_used = 1u;
    const bool ok = llama_memory_parallel_for(
            slices.size(),
            total_op_bytes,
            DL_PAR_MIN_BYTES,
            [&](size_t si) -> bool {
                const auto & sl = slices[si];
                const auto & op = ops[sl.op_idx];
                if (op.legacy_fn) {
                    return op.legacy_fn(op.ptr);
                }
                const uint8_t * tile_src = op.ptr + sl.row_start * op.row_bytes;
                if (op.is_2d) {
                    return op.tiled_2d_fn(tile_src, op.row_bytes, sl.row_start, sl.row_count);
                }
                return op.tiled_1d_fn(tile_src, sl.row_start, sl.row_count);
            },
            nullptr,
            DL_PAR_BYTES_PER_WORKER,
            &threads_used);

    batch_flush_max_threads = std::max(batch_flush_max_threads, threads_used);
    batch_flush_slice_count += slices.size();
    return ok;
}

bool llama_pinned_download_ring::run_1d_tiled_parallel(
        const uint8_t * tile_base,
        size_t row_bytes,
        size_t base_row_start,
        size_t tile_rows,
        const tiled_1d_fn_t & on_tile) {
    if (tile_rows == 0u || row_bytes == 0u) {
        return true;
    }
    const size_t total_bytes = tile_rows * row_bytes;
    const size_t hw          = llama_memory_available_cpus();
    const size_t n_slices    = compute_download_slice_count(total_bytes, total_bytes, tile_rows, hw);

    upload_callback_guard cb_guard(in_callback);

    if (n_slices <= 1u) {
        batch_flush_max_threads = std::max<size_t>(batch_flush_max_threads, 1u);
        batch_flush_slice_count += 1u;
        try {
            return on_tile(tile_base, base_row_start, tile_rows);
        } catch (...) {
            return false;
        }
    }

    const size_t base = tile_rows / n_slices;
    const size_t rem  = tile_rows % n_slices;

    size_t threads_used = 1u;
    const bool ok = llama_memory_parallel_for(
            n_slices,
            total_bytes,
            DL_PAR_MIN_BYTES,
            [&](size_t si) -> bool {
                const size_t lr0 = si * base + std::min(si, rem);
                const size_t lrc = base + (si < rem ? 1u : 0u);
                return on_tile(tile_base + lr0 * row_bytes, base_row_start + lr0, lrc);
            },
            nullptr,
            DL_PAR_BYTES_PER_WORKER,
            &threads_used);

    batch_flush_max_threads = std::max(batch_flush_max_threads, threads_used);
    batch_flush_slice_count += n_slices;
    return ok;
}

bool llama_pinned_download_ring::run_2d_tiled_parallel(
        const uint8_t * tile_base,
        size_t row_bytes,
        size_t src_stride,
        size_t base_row_start,
        size_t tile_rows,
        const tiled_2d_fn_t & on_tile) {
    if (tile_rows == 0u || row_bytes == 0u) {
        return true;
    }
    const size_t total_bytes = tile_rows * row_bytes;
    const size_t hw          = llama_memory_available_cpus();
    const size_t n_slices    = compute_download_slice_count(total_bytes, total_bytes, tile_rows, hw);

    upload_callback_guard cb_guard(in_callback);

    if (n_slices <= 1u) {
        batch_flush_max_threads = std::max<size_t>(batch_flush_max_threads, 1u);
        batch_flush_slice_count += 1u;
        try {
            return on_tile(tile_base, src_stride, base_row_start, tile_rows);
        } catch (...) {
            return false;
        }
    }

    const size_t base = tile_rows / n_slices;
    const size_t rem  = tile_rows % n_slices;

    size_t threads_used = 1u;
    const bool ok = llama_memory_parallel_for(
            n_slices,
            total_bytes,
            DL_PAR_MIN_BYTES,
            [&](size_t si) -> bool {
                const size_t lr0 = si * base + std::min(si, rem);
                const size_t lrc = base + (si < rem ? 1u : 0u);
                return on_tile(tile_base + lr0 * src_stride, src_stride, base_row_start + lr0, lrc);
            },
            nullptr,
            DL_PAR_BYTES_PER_WORKER,
            &threads_used);

    batch_flush_max_threads = std::max(batch_flush_max_threads, threads_used);
    batch_flush_slice_count += n_slices;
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
    if (in_callback) {
        return false;
    }
    if (nbytes == 0u) {
        return true;
    }
    if (!on_complete || !validate_1d_bounds(tensor, src_offset, nbytes)) {
        return false;
    }
    device_buf * db = resolve_buf(tensor);
    if (!db || nbytes > MAX_BUF_BYTES) {
        return false;
    }
    size_t aligned = (db->used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned > db->cap || nbytes > db->cap - aligned) {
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
    if (!ensure_geometric_capacity(db->ops)) {
        return false;
    }
    uint8_t * dst = db->ptr + aligned;
    db->used    = aligned + nbytes;
    db->touched = true;
    ggml_backend_tensor_get_async(db->backend.get(), tensor, dst, src_offset, nbytes);
    ++batch_async_transfers;
    pending_op op;
    op.ptr       = dst;
    op.nbytes    = nbytes;
    op.row_bytes = nbytes;
    op.n_rows    = 1u;
    op.is_2d     = false;
    op.legacy_fn = std::move(on_complete);
    db->ops.push_back(std::move(op));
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
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_copies == 0u) {
        return true;
    }
    if (!on_complete || !validate_2d_bounds(tensor, src_offset, row_bytes, n_copies, stride_tensor)) {
        return false;
    }
    const size_t nbytes = row_bytes * n_copies; // overflow-free via validate_2d_bounds
    device_buf * db = resolve_buf(tensor);
    if (!db || nbytes > MAX_BUF_BYTES) {
        return false;
    }
    size_t aligned = (db->used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned > db->cap || nbytes > db->cap - aligned) {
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
    if (!ensure_geometric_capacity(db->ops)) {
        return false;
    }
    uint8_t * dst = db->ptr + aligned;
    db->used    = aligned + nbytes;
    db->touched = true;
    ggml_backend_tensor_get_2d_async(db->backend.get(), tensor, dst, src_offset, row_bytes, n_copies, stride_tensor, row_bytes);
    ++batch_async_transfers;
    pending_op op;
    op.ptr       = dst;
    op.nbytes    = nbytes;
    op.row_bytes = row_bytes;
    op.n_rows    = n_copies;
    op.is_2d     = true;
    op.legacy_fn = std::move(on_complete);
    db->ops.push_back(std::move(op));
    return true;
}

bool llama_pinned_download_ring::enqueue_1d_tiled_impl(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_rows,
        tiled_1d_fn_t & on_tile,
        bool * out_callback_error) {
    if (out_callback_error) {
        *out_callback_error = false;
    }
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_rows == 0u) {
        return true;
    }
    if (!on_tile || n_rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return false;
    }
    const size_t nbytes = n_rows * row_bytes;
    if (!validate_1d_bounds(tensor, src_offset, nbytes)) {
        return false;
    }
    device_buf * db = resolve_buf(tensor);
    if (!db || nbytes > MAX_BUF_BYTES) {
        return false;
    }
    size_t aligned = (db->used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned > db->cap || nbytes > db->cap - aligned) {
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
    if (!ensure_geometric_capacity(db->ops)) {
        return false;
    }
    uint8_t * dst = db->ptr + aligned;
    db->used    = aligned + nbytes;
    db->touched = true;
    ggml_backend_tensor_get_async(db->backend.get(), tensor, dst, src_offset, nbytes);
    ++batch_async_transfers;
    pending_op op;
    op.ptr         = dst;
    op.nbytes      = nbytes;
    op.row_bytes   = row_bytes;
    op.n_rows      = n_rows;
    op.is_2d       = false;
    op.tiled_1d_fn = std::move(on_tile);
    db->ops.push_back(std::move(op));
    return true;
}

bool llama_pinned_download_ring::enqueue_2d_tiled_impl(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        tiled_2d_fn_t & on_tile,
        bool * out_callback_error) {
    if (out_callback_error) {
        *out_callback_error = false;
    }
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_copies == 0u) {
        return true;
    }
    if (!on_tile || !validate_2d_bounds(tensor, src_offset, row_bytes, n_copies, stride_tensor)) {
        return false;
    }
    const size_t nbytes = row_bytes * n_copies; // overflow-free via validate_2d_bounds
    device_buf * db = resolve_buf(tensor);
    if (!db || nbytes > MAX_BUF_BYTES) {
        return false;
    }
    size_t aligned = (db->used + (ALIGN_BYTES - 1u)) & ~(ALIGN_BYTES - 1u);
    if (aligned > db->cap || nbytes > db->cap - aligned) {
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
    if (!ensure_geometric_capacity(db->ops)) {
        return false;
    }
    uint8_t * dst = db->ptr + aligned;
    db->used    = aligned + nbytes;
    db->touched = true;
    ggml_backend_tensor_get_2d_async(db->backend.get(), tensor, dst, src_offset, row_bytes, n_copies, stride_tensor, row_bytes);
    ++batch_async_transfers;
    pending_op op;
    op.ptr         = dst;
    op.nbytes      = nbytes;
    op.row_bytes   = row_bytes;
    op.n_rows      = n_copies;
    op.is_2d       = true;
    op.tiled_2d_fn = std::move(on_tile);
    db->ops.push_back(std::move(op));
    return true;
}

bool llama_pinned_download_ring::enqueue_1d_tiled(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_rows,
        tiled_1d_fn_t on_tile,
        bool * out_callback_error) {
    return enqueue_1d_tiled_impl(tensor, src_offset, row_bytes, n_rows, on_tile, out_callback_error);
}

bool llama_pinned_download_ring::enqueue_2d_tiled(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        tiled_2d_fn_t on_tile,
        bool * out_callback_error) {
    return enqueue_2d_tiled_impl(tensor, src_offset, row_bytes, n_copies, stride_tensor, on_tile, out_callback_error);
}

bool llama_pinned_download_ring::download_1d_tiled(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_rows,
        tiled_1d_fn_t on_tile) {
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_rows == 0u) {
        return true;
    }
    if (!on_tile || n_rows > std::numeric_limits<size_t>::max() / row_bytes) {
        return false;
    }
    const size_t total_bytes = n_rows * row_bytes;
    if (!validate_1d_bounds(tensor, src_offset, total_bytes)) {
        return false;
    }

    device_buf * db = resolve_buf(tensor);
    if (db && total_bytes <= MAX_BUF_BYTES) {
        bool cb_err = false;
        if (enqueue_1d_tiled_impl(tensor, src_offset, row_bytes, n_rows, on_tile, &cb_err)) {
            return true;
        }
        if (cb_err) {
            return false;
        }
    }

    if (db && db->touched) {
        if (!flush_device(*db)) {
            return false;
        }
    }

    if (!db && is_direct_cpu_tensor(tensor)) {
        const auto * base_src  = static_cast<const uint8_t *>(tensor->data) + src_offset;
        const size_t req_align = tensor_elem_align(tensor->type);
        if ((reinterpret_cast<uintptr_t>(base_src) % req_align) == 0u &&
            (row_bytes % req_align) == 0u) {
            ++batch_sync_transfers;
            return run_1d_tiled_parallel(base_src, row_bytes, 0u, n_rows, on_tile);
        }
    }

    staging_trim_guard trim_guard { fallback_staging, DEFAULT_BUF_BYTES };
    const size_t tile_cap      = std::max(row_bytes, DEFAULT_BUF_BYTES);
    const size_t rows_per_tile = std::max<size_t>(1u, tile_cap / row_bytes);
    const size_t max_tile_rows = std::min(n_rows, rows_per_tile);
    if (!resize_exact_staging(fallback_staging, max_tile_rows * row_bytes)) {
        return false;
    }
    for (size_t r0 = 0u; r0 < n_rows; r0 += rows_per_tile) {
        const size_t cnt = std::min(rows_per_tile, n_rows - r0);
        ggml_backend_tensor_get(tensor, fallback_staging.data(), src_offset + r0 * row_bytes, cnt * row_bytes);
        ++batch_sync_transfers;
        if (!run_1d_tiled_parallel(fallback_staging.data(), row_bytes, r0, cnt, on_tile)) {
            return false;
        }
    }
    return true;
}

bool llama_pinned_download_ring::download_2d_tiled(
        const ggml_tensor * tensor,
        size_t src_offset,
        size_t row_bytes,
        size_t n_copies,
        size_t stride_tensor,
        tiled_2d_fn_t on_tile) {
    if (in_callback) {
        return false;
    }
    if (row_bytes == 0u || n_copies == 0u) {
        return true;
    }
    if (!on_tile || !validate_2d_bounds(tensor, src_offset, row_bytes, n_copies, stride_tensor)) {
        return false;
    }
    const size_t total_bytes = n_copies * row_bytes; // overflow-free via validate_2d_bounds

    device_buf * db = resolve_buf(tensor);
    if (db && total_bytes <= MAX_BUF_BYTES) {
        bool cb_err = false;
        if (enqueue_2d_tiled_impl(tensor, src_offset, row_bytes, n_copies, stride_tensor, on_tile, &cb_err)) {
            return true;
        }
        if (cb_err) {
            return false;
        }
    }

    if (db && db->touched) {
        if (!flush_device(*db)) {
            return false;
        }
    }

    if (!db && is_direct_cpu_tensor(tensor)) {
        const auto * base_src   = static_cast<const uint8_t *>(tensor->data) + src_offset;
        const size_t req_align  = tensor_elem_align(tensor->type);
        const size_t cpu_stride = (n_copies > 1u) ? stride_tensor : row_bytes;
        if ((reinterpret_cast<uintptr_t>(base_src) % req_align) == 0u &&
            (row_bytes % req_align) == 0u &&
            (cpu_stride % req_align) == 0u) {
            ++batch_sync_transfers;
            return run_2d_tiled_parallel(base_src, row_bytes, cpu_stride, 0u, n_copies, on_tile);
        }
    }

    staging_trim_guard trim_guard { fallback_staging, DEFAULT_BUF_BYTES };
    const size_t tile_cap      = std::max(row_bytes, DEFAULT_BUF_BYTES);
    const size_t rows_per_tile = std::max<size_t>(1u, tile_cap / row_bytes);
    const size_t max_tile_rows = std::min(n_copies, rows_per_tile);
    if (!resize_exact_staging(fallback_staging, max_tile_rows * row_bytes)) {
        return false;
    }
    for (size_t r0 = 0u; r0 < n_copies; r0 += rows_per_tile) {
        const size_t cnt = std::min(rows_per_tile, n_copies - r0);
        ggml_backend_tensor_get_2d(
                tensor,
                fallback_staging.data(),
                src_offset + r0 * stride_tensor,
                row_bytes,
                cnt,
                stride_tensor,
                row_bytes);
        ++batch_sync_transfers;
        if (!run_2d_tiled_parallel(fallback_staging.data(), row_bytes, row_bytes, r0, cnt, on_tile)) {
            return false;
        }
    }
    return true;
}

bool llama_pinned_download_ring::finish() {
    if (in_callback) {
        return false;
    }
    bool ok = true;
    for (auto & [dev, db] : bufs) {
        if (db && db->usable && (db->touched || db->sync_failed)) {
            if (!flush_device(*db)) {
                ok = false;
            }
        }
    }
    return ok;
}

void llama_pinned_download_ring::abort_and_sync() noexcept {
    if (in_callback) {
        return;
    }
    for (auto & [dev, db] : bufs) {
        if (!db || !db->usable || (!db->touched && !db->sync_failed)) {
            continue;
        }
        bool backend_ok = false;
        try {
            ggml_backend_synchronize(db->backend.get());
            backend_ok = true;
        } catch (...) {
            backend_ok = false;
        }
        db->ops.clear();
        if (backend_ok) {
            db->used        = 0u;
            db->touched     = false;
            db->sync_failed = false;
        } else {
            db->sync_failed = true;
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

    const size_t hw = llama_memory_available_cpus();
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

bool llama_memory_append_writable_range(
        std::vector<llama_memory_byte_range> & ranges,
        const void * ptr,
        size_t nbytes) {
    if (nbytes == 0u) {
        return true;
    }
    if (!ptr) {
        return false;
    }
    const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
    if (nbytes > std::numeric_limits<uintptr_t>::max() - lo) {
        return false;
    }
    try {
        ranges.push_back({ lo, lo + nbytes });
    } catch (...) {
        return false;
    }
    return true;
}

bool llama_memory_ranges_pairwise_disjoint(std::vector<llama_memory_byte_range> & ranges) {
    if (ranges.size() <= 1u) {
        return true;
    }
    std::sort(ranges.begin(), ranges.end(), [](const llama_memory_byte_range & a, const llama_memory_byte_range & b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    for (size_t i = 1u; i < ranges.size(); ++i) {
        if (ranges[i].lo < ranges[i - 1u].hi) {
            return false;
        }
    }
    return true;
}

bool llama_memory_type_supports_f32_roundtrip(ggml_type type, uint32_t n_cols) {
    if (n_cols == 0u) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: {
            const auto * traits = ggml_get_type_traits(type);
            return traits != nullptr
                && traits->from_float_ref != nullptr
                && traits->to_float != nullptr
                && traits->blck_size > 0
                && n_cols <= (uint32_t) std::numeric_limits<int>::max()
                && (n_cols % (uint32_t) traits->blck_size) == 0u;
        }
        default:
            return false;
    }
}

bool llama_memory_validate_quant_f32_blocks(ggml_type dst_type, const float * src, int64_t n_elems) {
    if (!src || n_elems <= 0 || n_elems > (int64_t) std::numeric_limits<int>::max()) {
        return false;
    }
    const auto * traits = ggml_get_type_traits(dst_type);
    if (!traits || !traits->from_float_ref || !traits->to_float ||
        traits->blck_size <= 0 || (n_elems % traits->blck_size) != 0) {
        return false;
    }
    const int64_t blck = traits->blck_size;
    const int64_t nb   = n_elems / blck;

    switch (dst_type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0: {
            const float denom = (dst_type == GGML_TYPE_Q8_0) ? 127.0f
                              : (dst_type == GGML_TYPE_Q4_0) ? -8.0f
                                                             : -16.0f;
            for (int64_t b = 0; b < nb; ++b) {
                const float * blk = src + b * blck;
                float amax = 0.0f;
                float vmax = 0.0f;
                for (int64_t j = 0; j < blck; ++j) {
                    const float v = blk[j];
                    if (!std::isfinite(v)) {
                        return false;
                    }
                    const float av = std::fabs(v);
                    if (av > amax) {
                        amax = av;
                        vmax = v;
                    }
                }
                const float d = ((dst_type == GGML_TYPE_Q8_0) ? amax : vmax) / denom;
                if (!std::isfinite(d) || (ggml_fp32_to_fp16(d) & 0x7C00u) == 0x7C00u) {
                    return false;
                }
                if (d != 0.0f) {
                    const float id = 1.0f / d;
                    if (!std::isfinite(id)) {
                        return false;
                    }
                    for (int64_t j = 0; j < blck; ++j) {
                        const float scaled = blk[j] * id;
                        if (!std::isfinite(scaled)) {
                            return false;
                        }
                        if (dst_type == GGML_TYPE_Q8_0) {
                            const float r = std::round(scaled);
                            if (r < -128.0f || r > 127.0f) {
                                return false;
                            }
                        } else if (dst_type == GGML_TYPE_Q4_0) {
                            const float s = scaled + 8.5f;
                            if (s < 0.0f || s > 127.0f) {
                                return false;
                            }
                        } else {
                            const float s = scaled + 16.5f;
                            if (s < 0.0f || s > 127.0f) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1: {
            const float denom = (dst_type == GGML_TYPE_Q4_1) ? 15.0f : 31.0f;
            for (int64_t b = 0; b < nb; ++b) {
                const float * blk = src + b * blck;
                float vmin = std::numeric_limits<float>::max();
                float vmax = -std::numeric_limits<float>::max();
                for (int64_t j = 0; j < blck; ++j) {
                    const float v = blk[j];
                    if (!std::isfinite(v)) {
                        return false;
                    }
                    if (v < vmin) vmin = v;
                    if (v > vmax) vmax = v;
                }
                const float span = vmax - vmin;
                if (!std::isfinite(span)) {
                    return false;
                }
                const float d = span / denom;
                if (!std::isfinite(d) ||
                    (ggml_fp32_to_fp16(d) & 0x7C00u) == 0x7C00u ||
                    (ggml_fp32_to_fp16(vmin) & 0x7C00u) == 0x7C00u) {
                    return false;
                }
                if (d != 0.0f) {
                    const float id = 1.0f / d;
                    if (!std::isfinite(id)) {
                        return false;
                    }
                    for (int64_t j = 0; j < blck; ++j) {
                        const float diff   = blk[j] - vmin;
                        const float scaled = diff * id;
                        const float s      = scaled + 0.5f;
                        if (!std::isfinite(s)) {
                            return false;
                        }
                        if (dst_type == GGML_TYPE_Q4_1) {
                            if (s < 0.0f || s > 127.0f) {
                                return false;
                            }
                        } else {
                            if (s < 0.0f || s >= 256.0f) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool llama_memory_parallel_for_raw(
        size_t n_tasks,
        size_t total_bytes,
        size_t min_parallel_bytes,
        llama_memory_parallel_fn_t fn,
        void * ctx,
        size_t * out_first_failed,
        size_t min_bytes_per_worker,
        size_t * out_threads_used) {
    if (n_tasks == 0u) {
        if (out_threads_used) {
            *out_threads_used = 0u;
        }
        return true;
    }
    if (!fn) {
        if (out_first_failed) {
            *out_first_failed = 0u;
        }
        if (out_threads_used) {
            *out_threads_used = 0u;
        }
        return false;
    }

    const size_t hw = llama_memory_available_cpus();
    size_t max_by_bytes = n_tasks;
    if (min_bytes_per_worker > 0u) {
        max_by_bytes = std::max<size_t>(1u, total_bytes / min_bytes_per_worker);
    }
    const size_t n_threads = (total_bytes >= min_parallel_bytes && n_tasks > 1u && hw > 1u)
            ? std::min({ hw, n_tasks, max_by_bytes })
            : 1u;

    if (n_threads <= 1u) {
        if (out_threads_used) {
            *out_threads_used = 1u;
        }
        for (size_t i = 0u; i < n_tasks; ++i) {
            bool ok = false;
            try {
                ok = fn(ctx, i);
            } catch (...) {
                ok = false;
            }
            if (!ok) {
                if (out_first_failed) {
                    *out_first_failed = i;
                }
                return false;
            }
        }
        return true;
    }

    std::atomic<size_t> next_task{0u};
    std::atomic<bool>   failed{false};
    std::atomic<size_t> first_fail{std::numeric_limits<size_t>::max()};

    auto record_fail = [&](size_t idx) noexcept {
        size_t cur = first_fail.load(std::memory_order_relaxed);
        while (idx < cur && !first_fail.compare_exchange_weak(
                cur, idx, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }
        failed.store(true, std::memory_order_release);
    };

    auto worker = [&]() noexcept {
        while (!failed.load(std::memory_order_acquire)) {
            const size_t idx = next_task.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= n_tasks) {
                break;
            }
            bool ok = false;
            try {
                ok = fn(ctx, idx);
            } catch (...) {
                ok = false;
            }
            if (!ok) {
                record_fail(idx);
                break;
            }
        }
    };

    size_t actual_threads = 1u;
    {
        std::vector<std::thread> threads;
        try {
            threads.reserve(n_threads - 1u);
        } catch (...) {
        }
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
        actual_threads = 1u + threads.size();
        worker();
    }

    if (out_threads_used) {
        *out_threads_used = actual_threads;
    }

    if (failed.load(std::memory_order_acquire)) {
        if (out_first_failed) {
            *out_first_failed = first_fail.load(std::memory_order_acquire);
        }
        return false;
    }
    return true;
}

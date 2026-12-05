#include "dispatch_registration/common/dispatch-get-rows-support.h"
#include "dispatch_registration/common/dispatch-small-rows.h"
#include "dispatch_registration/common/moe-placement-guard.h"
#include "ggml-hrx.h"
#include "hrx-1bit-safety.h"
#include "runtime/failure-status.h"
#include "runtime/host-memory-available.h"
#include "ggml-hrx-dmabuf.h"

#include "backend-buffer-binding.h"
#include "backend-context.h"
#include "fused-context-claim.h"
#include "model-buffer-from-mmap.h"
#include "host-weight-placement.h"
#include "placement-active.h"
#include "placement-classification.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "graph/op-params.h"
#include "hip/hip-capabilities.h"
#include "qwen4exp-hrx-support.h"
#include "hrx_runtime.h"
#include "hrx-api-compat.h"
#include "kernel-corpus/kernel-corpus.h"
#include "binary-limits.h"
#include "loom-jit.h"
#include "runtime/hrx-sleeping-wait.h"
#include "runtime/host-memory.h"
#include "runtime/graph-executor.h"
#include "runtime/graph-program-cache.h"
#include "runtime/kernel-executable-cache.h"
#include "runtime/prepared-command-program-cache.h"
#include "runtime/transient-arena.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

static constexpr size_t      GGML_HRX_ALIGNMENT     = 256;
// GGML represents tensor locations as host pointers and derives view/arena offsets with ordinary pointer arithmetic.
// Device-local HRX buffers have no host address to return, so expose a non-null sentinel base as an offset coordinate.
static constexpr uintptr_t   GGML_HRX_FAKE_PTR_BASE = 0x1000;
static std::atomic<uint64_t> g_allocation_generation{ 1 };

static bool environment_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

static void log_hrx_device_event(void *, const hrx_device_event_t * event) {
    if (event == nullptr || event->type != HRX_DEVICE_EVENT_TYPE_ASAN_REPORT || event->payload.data == nullptr ||
        event->payload.data_length < sizeof(hrx_device_asan_report_t)) {
        return;
    }
    hrx_device_asan_report_t report;
    std::memcpy(&report, event->payload.data, sizeof(report));
    ggml::hrx::onebit::poison_device(report.access_kind, report.fault_address);
    GGML_LOG_ERROR("HRX ASAN: executable=%" PRIu64 " export=%u site=%" PRIu64 " access=%u address=0x%016" PRIx64
                   " length=%" PRIu64 " workgroup=(%u,%u,%u) workitem=(%u,%u,%u) shadow=0x%016" PRIx64
                   " value=0x%016" PRIx64 " dispatch=0x%016" PRIx64 "\n",
                   event->source.executable_id, event->source.export_ordinal, report.site_id, report.access_kind,
                   report.fault_address, report.access_length, report.workgroup_id[0], report.workgroup_id[1],
                   report.workgroup_id[2], report.workitem_id[0], report.workitem_id[1], report.workitem_id[2],
                   report.shadow_address, report.shadow_value, report.source_dispatch_ptr);
}

static bool hrx_check(hrx_status_t status, const char * expression, const char * file, int line) {
    if (hrx_status_is_ok(status)) {
        return true;
    }
    char * message = nullptr;
    size_t length  = 0;
    hrx_status_to_string(status, &message, &length);
    GGML_LOG_ERROR("%s:%d: %s failed: %s\n", file, line, expression,
                   message != nullptr ? message : "unknown HRX error");
    hrx_status_free_message(message);
    hrx_status_ignore(status);
    return false;
}

#define HRX_CHECK(expression) hrx_check((expression), #expression, __FILE__, __LINE__)

}  // namespace

ggml_backend_hrx_reg_context::~ggml_backend_hrx_reg_context() {
    for (auto & context : device_contexts) {
        if (context->copy_staging != nullptr) {
            hrx_buffer_release(context->copy_staging);
            context->copy_staging = nullptr;
        }
        if (context->buffer_stream != nullptr) {
            hrx_stream_release(context->buffer_stream);
        }
        // Owned groups: a queue and a device are handles the registry retained, so it releases them itself; the group
        // goes last and then the runtime ("Final release synchronously destroys the group's devices").
        if (context->queue != nullptr) {
            hrx_queue_release(context->queue);
        }
        if (context->device != nullptr) {
            hrx_device_release(context->device);
        }
    }
    if (group != nullptr) {
        hrx_device_group_release(group);
    }
    if (runtime != nullptr) {
        hrx_runtime_release(runtime);
    }
}

namespace {

static std::optional<std::string> device_string_property(hrx_device_t          device,
                                                         hrx_device_property_t property,
                                                         const char *          property_name) {
    std::vector<char> buffer(64);
    while (buffer.size() <= 4096) {
        hrx_status_t status = hrx_device_get_property(device, property, buffer.data(), buffer.size());
        if (hrx_status_is_ok(status)) {
            return std::string(buffer.data());
        }
        if (hrx_status_code(status) != HRX_STATUS_OUT_OF_RANGE) {
            hrx_check(status, property_name, __FILE__, __LINE__);
            return std::nullopt;
        }
        hrx_status_ignore(status);
        buffer.resize(buffer.size() * 2);
    }
    GGML_LOG_ERROR("%s exceeds the maximum supported property string length\n", property_name);
    return std::nullopt;
}

static ggml_guid_t ggml_backend_hrx_guid() {
    static ggml_guid guid = {
        0xd2, 0x3d, 0x72, 0x83, 0xb2, 0x82, 0x4d, 0xe0, 0x8a, 0x3e, 0x21, 0x1d, 0x68, 0x87, 0x2f, 0x4b,
    };
    return &guid;
}

static ggml_backend_hrx_device_context * device_context(ggml_backend_dev_t device) {
    return static_cast<ggml_backend_hrx_device_context *>(device->context);
}

static ggml_backend_hrx_buffer_context * buffer_context(ggml_backend_buffer_t buffer) {
    return ggml_backend_hrx_buffer_context_from_buffer(buffer);
}

// Releases the handles a device context retained, stream before queue before device (the order the owned-group
// lifetime requires: a stream holds its queue, a queue its device). Used by the registration path when a device is
// refused after its handles exist, and by nothing else -- the steady-state teardown is the registry destructor.
static void release_device_resources(ggml_backend_hrx_device_context * context) {
    if (context->buffer_stream != nullptr) {
        hrx_stream_release(context->buffer_stream);
        context->buffer_stream = nullptr;
    }
    if (context->queue != nullptr) {
        hrx_queue_release(context->queue);
        context->queue = nullptr;
    }
    if (context->device != nullptr) {
        hrx_device_release(context->device);
        context->device = nullptr;
    }
}

static size_t tensor_offset(const ggml_backend_hrx_buffer_context * context, const ggml_tensor * tensor) {
    return ggml_backend_hrx_tensor_offset(context, tensor);
}

static const char * buffer_type_name(ggml_backend_buffer_type_t buft) {
    return static_cast<ggml_backend_hrx_buffer_type_context *>(buft->context)->name.c_str();
}

static bool buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return static_cast<ggml_backend_hrx_buffer_type_context *>(buft->context)->host_visible;
}

static bool buffer_submit_and_wait(ggml_backend_hrx_device_context * device,
                                   hrx_status_t (*submit)(hrx_stream_t, void *),
                                   void * user_data) {
    std::lock_guard<std::mutex> lock(device->buffer_stream_mutex);
    if (ggml::hrx::onebit::device_poisoned(__func__)) {
        return false;
    }
    if (!HRX_CHECK(submit(device->buffer_stream, user_data))) {
        ggml::hrx::onebit::poison_device(0, 0);
        return false;
    }
    if (!HRX_CHECK(hrx_stream_synchronize(device->buffer_stream))) {
        ggml::hrx::onebit::poison_device(0, 0);
        return false;
    }
    return true;
}

struct FillBufferArgs {
    hrx_buffer_t buffer;
    size_t       offset;
    size_t       size;
    uint8_t      value;
};

static hrx_status_t submit_fill_buffer(hrx_stream_t stream, void * user_data) {
    auto * args = static_cast<FillBufferArgs *>(user_data);
    return hrx_stream_fill_buffer(stream, args->buffer, args->offset, args->size, &args->value, sizeof(args->value));
}

struct CopyBufferArgs {
    hrx_buffer_t source;
    size_t       source_offset;
    hrx_buffer_t destination;
    size_t       destination_offset;
    size_t       size;
};

static hrx_status_t submit_copy_buffer(hrx_stream_t stream, void * user_data) {
    auto * args = static_cast<CopyBufferArgs *>(user_data);
    return hrx_stream_copy_buffer(stream, args->source, args->source_offset, args->destination,
                                  args->destination_offset, args->size);
}

static void buffer_free(ggml_backend_buffer_t buffer) {
    auto * context = buffer_context(buffer);
    const bool owned_buffer = !context->imported;
    const bool host_backed = context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
    const bool registered_host_buffer = owned_buffer && host_backed;
    if (registered_host_buffer) {
        context->device->host_buffers.remove(context->buffer);
    }
    if (owned_buffer && context->buffer != nullptr) {
        // engine #2393: an import borrows the parent allocation's handle; releasing it here would free memory the
        // importer does not own.
        hrx_buffer_release(context->buffer);
    }
    if (owned_buffer) {
        // engine #2393: only a buffer that CHARGED the pool may credit it back. pool_release saturates, so an
        // imported buffer would not underflow -- it would quietly subtract from budget it never reserved.
        ggml::hrx::onebit::pool_release(buffer->size);
    }
    delete context;
}

static void buffer_memset(ggml_backend_buffer_t buffer,
                          ggml_tensor *         tensor,
                          uint8_t               value,
                          size_t                offset,
                          size_t                size) {
    if (size == 0) {
        return;
    }
    auto *       context            = buffer_context(buffer);
    const size_t destination_offset = tensor_offset(context, tensor) + offset;
    GGML_ASSERT(destination_offset <= buffer->size && size <= buffer->size - destination_offset);
    if (context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE)) {
        std::memset(context->base + destination_offset, value, size);
        return;
    }
    FillBufferArgs args{ context->buffer, destination_offset, size, value };
    if (!buffer_submit_and_wait(context->device, submit_fill_buffer, &args)) {
        GGML_LOG_ERROR("%s: HRX buffer fill failed\n", __func__);
    }
}

// engine #696: host copies are ordered with the compute dispatches. libhrx's hrx_synchronous_h2d/d2h submit on
// device->transfer_queue with an empty wait list, so a copy can overtake the dispatch that produces or consumes
// those bytes; the hrx_stream_* copies record into a stream command buffer and queue behind the dispatches on the
// one dispatch queue, and the synchronize that follows completes them before the caller continues. The staging
// buffer is kept per device (few distinct sizes) instead of being allocated per copy: per-copy allocate/release is
// what libhrx's per-size pools retain (engine #669).
// engine #856: the staging buffer is capped, and a larger copy goes through it in chunks. Sizing it to the largest
// copy kept one host-mapped buffer the size of the largest weight (995 MiB on a 27B, usually the token embedding)
// resident in GTT for the life of the process, only to stage the load. Each chunk is synchronized before the
// buffer is reused, so the ordering of engine #696 is unchanged. The callers hold buffer_stream_mutex across all
// chunks of one copy, so no other staged copy can reallocate the buffer between them. The buffer still never
// shrinks: it stays at most kCopyStagingChunk per device for the life of the process, kept for reuse on purpose.
static constexpr size_t kCopyStagingChunk = 64ull << 20;

static bool ensure_copy_staging(ggml_backend_hrx_device_context * device, size_t size) {
    if (device->copy_staging_size >= size) {
        return true;
    }
    hrx_buffer_t staging = nullptr;
    void *       mapped  = nullptr;
    if (!ggml::hrx::allocate_mapped_host_staging_buffer(device->device, size, staging, mapped).success()) {
        return false;
    }
    if (device->copy_staging != nullptr) {
        hrx_buffer_release(device->copy_staging);
    }
    device->copy_staging        = staging;
    device->copy_staging_size   = size;
    device->copy_staging_mapped = mapped;
    return true;
}

static bool ordered_upload(ggml_backend_hrx_device_context * device,
                           const void *                    data,
                           size_t                          size,
                           hrx_buffer_t                    destination,
                           size_t                          offset) {
    std::lock_guard<std::mutex> lock(device->buffer_stream_mutex);
    const size_t                chunk = std::min(size, kCopyStagingChunk);
    if (!ensure_copy_staging(device, chunk)) {
        return false;
    }
    const auto * source = static_cast<const uint8_t *>(data);
    for (size_t done = 0; done < size; done += chunk) {
        const size_t n = std::min(chunk, size - done);
        std::memcpy(device->copy_staging_mapped, source + done, n);
        if (!HRX_CHECK(hrx_stream_copy_buffer(device->buffer_stream, device->copy_staging, 0, destination,
                                              offset + done, n)) ||
            !HRX_CHECK(hrx_stream_synchronize(device->buffer_stream))) {
            return false;
        }
    }
    return true;
}

static bool ordered_download(ggml_backend_hrx_device_context * device,
                             hrx_buffer_t                    source,
                             size_t                          offset,
                             void *                          data,
                             size_t                          size) {
    std::lock_guard<std::mutex> lock(device->buffer_stream_mutex);
    const size_t                chunk = std::min(size, kCopyStagingChunk);
    if (!ensure_copy_staging(device, chunk)) {
        return false;
    }
    auto * destination = static_cast<uint8_t *>(data);
    for (size_t done = 0; done < size; done += chunk) {
        const size_t n = std::min(chunk, size - done);
        if (!HRX_CHECK(hrx_stream_copy_buffer(device->buffer_stream, source, offset + done, device->copy_staging, 0,
                                              n)) ||
            !HRX_CHECK(hrx_stream_synchronize(device->buffer_stream))) {
            return false;
        }
        std::memcpy(destination + done, device->copy_staging_mapped, n);
    }
    return true;
}

static void buffer_set(ggml_backend_buffer_t buffer,
                       ggml_tensor *         tensor,
                       const void *          data,
                       size_t                offset,
                       size_t                size) {
    if (size == 0) {
        return;
    }
    auto *       context            = buffer_context(buffer);
    const size_t destination_offset = tensor_offset(context, tensor) + offset;
    GGML_ASSERT(destination_offset <= buffer->size && size <= buffer->size - destination_offset);
    if (context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE)) {
        std::memmove(context->base + destination_offset, data, size);
        return;
    }
    if (!ordered_upload(context->device, data, size, context->buffer, destination_offset)) {
        GGML_LOG_ERROR("%s: HRX buffer upload failed\n", __func__);
    }
}

static void buffer_get(ggml_backend_buffer_t buffer,
                       const ggml_tensor *   tensor,
                       void *                data,
                       size_t                offset,
                       size_t                size) {
    if (size == 0) {
        return;
    }
    auto *       context       = buffer_context(buffer);
    const size_t source_offset = tensor_offset(context, tensor) + offset;
    GGML_ASSERT(source_offset <= buffer->size && size <= buffer->size - source_offset);
    if (context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE)) {
        std::memcpy(data, context->base + source_offset, size);
        return;
    }
    if (!ordered_download(context->device, context->buffer, source_offset, data, size)) {
        GGML_LOG_ERROR("%s: HRX buffer download failed\n", __func__);
    }
}

static bool buffer_copy(ggml_backend_buffer_t buffer, const ggml_tensor * source, ggml_tensor * destination) {
    ggml_backend_buffer_t source_buffer = source->view_src != nullptr ? source->view_src->buffer : source->buffer;
    if (source_buffer == nullptr || source_buffer->iface.get_base != ggml_backend_hrx_buffer_base) {
        return false;
    }
    auto * source_context      = buffer_context(source_buffer);
    auto * destination_context = buffer_context(buffer);
    if (source_context->device != destination_context->device) {
        return false;
    }
    const size_t source_offset      = tensor_offset(source_context, source);
    const size_t destination_offset = tensor_offset(destination_context, destination);
    const size_t size               = ggml_nbytes(source);
    if (source_offset > source_buffer->size || size > source_buffer->size - source_offset ||
        destination_offset > buffer->size || size > buffer->size - destination_offset) {
        return false;
    }
    const bool source_imported      = source_context->imported;
    const bool destination_imported = destination_context->imported;
    const bool both_imported = source_imported && destination_imported;
    // The transfer calls take a queue now, not a device. These run on the device's compute queue (family 0, the queue
    // the streams here already use): the old hrx_synchronous_h2d/d2h picked libhrx's own transfer queue with an empty
    // wait list, i.e. an unordered submission; the same queue the dispatches use is strictly more ordered, never less,
    // and it is the only queue this context owns. `_linear` is the same call with the length passed explicitly.
    if (both_imported) {
        std::memmove(destination_context->base + destination_offset, source_context->base + source_offset, size);
    } else if (source_imported) {
        if (!HRX_CHECK(hrx_synchronous_h2d_linear(destination_context->device->queue,
                                                  source_context->base + source_offset,
                                                  destination_context->buffer, destination_offset, size))) {
            return false;
        }
    } else if (destination_imported) {
        if (!HRX_CHECK(hrx_synchronous_d2h_linear(source_context->device->queue, source_context->buffer, source_offset,
                                                  destination_context->base + destination_offset, size))) {
            return false;
        }
    } else {
        CopyBufferArgs args{ source_context->buffer, source_offset, destination_context->buffer, destination_offset,
                             size };
        if (!buffer_submit_and_wait(destination_context->device, submit_copy_buffer, &args)) {
            return false;
        }
    }
    return true;
}

static void buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    if (buffer->size == 0) {
        return;
    }
    auto * context = buffer_context(buffer);
    if (context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE)) {
        std::memset(context->base, value, buffer->size);
        return;
    }
    FillBufferArgs args{ context->buffer, 0, buffer->size, value };
    if (!buffer_submit_and_wait(context->device, submit_fill_buffer, &args)) {
        GGML_LOG_ERROR("%s: HRX buffer clear failed\n", __func__);
    }
}

static const ggml_backend_buffer_i buffer_i = {
    buffer_free, ggml_backend_hrx_buffer_base,
    nullptr,     buffer_memset,
    buffer_set,  buffer_get,
    nullptr,     nullptr,
    buffer_copy, buffer_clear,
    nullptr,
};

// engine #1502 (#251) calls this from buffer_alloc, eight hundred lines above its definition, with no declaration in
// scope - so the translation unit does not compile ("'device_free_total' was not declared in this scope"). One forward
// declaration is enough; the definition and its callers are unchanged.
// The declaration must match the definition's type: it is `bool` (it reports whether the driver counters were
// available). Two merges each added a forward declaration - #252's above, #240's `bool` one further down - and the
// `void`/`bool` pair is an ambiguous redeclaration, so the translation unit fails to compile at the `bool` declaration
// and the pin builds for nobody. One word, and every lane that builds this pin is unblocked.
static bool device_free_total(ggml_backend_hrx_device_context * device_ctx, size_t & free_bytes, size_t & total_bytes);

static ggml_backend_buffer_t buffer_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml::hrx::onebit::poison_selftest();  // no-op unless GGML_HRX_POISON_SELFTEST=1
    if (ggml::hrx::onebit::device_poisoned(__func__)) {
        return nullptr;
    }
    auto *            type_context        = static_cast<ggml_backend_hrx_buffer_type_context *>(buft->context);
    const bool        host_visible        = type_context->host_visible;
    const bool        direct_host_binding = host_visible && type_context->device->use_direct_host_bindings;
    hrx_memory_type_t memory_type         = HRX_MEMORY_TYPE_DEVICE_LOCAL;
    // Direct command-program bindings require coherent CPU/GPU visibility. Otherwise HRX host buffers are pinned
    // transfer memory: DEVICE_VISIBLE permits handle-based stream copies without implying direct device access.
    if (host_visible) {
        // host-mapped buffers are read by the host, so they are coherent regardless of direct bindings
        memory_type = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_DEVICE_VISIBLE | HRX_MEMORY_TYPE_HOST_COHERENT;
    }
    hrx_buffer_params_t params = {
        memory_type,
        HRX_MEMORY_ACCESS_ALL,
        host_visible ?
            HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_SCOPED | HRX_BUFFER_USAGE_MAPPING_PERSISTENT :
            HRX_BUFFER_USAGE_DEFAULT,
    };
    // one call into our safety layer: charge the pool, and say no when it would not fit
    if (size > 0 && !ggml::hrx::onebit::pool_reserve(type_context->device->memory_budget, size,
                                                    host_visible ? "a host buffer" : "a device buffer")) {
        return nullptr;
    }
    hrx_buffer_t allocation = nullptr;
    // A 256-byte tail the tensors never own. hrx-system 5fbb30ba84 allocates exactly, so a binding that ends on a page
    // boundary is followed by an unmapped page, and a kernel load that reaches even one byte past the binding faults the
    // GPU (a page fault -> MES REMOVE_QUEUE timeout -> MODE2 reset; on 2026-12-04 a second one hung strixhalo). The old
    // ROCr allocator sub-allocated with slack, which hid such reads. dense.iq4_nl.f32_f32_decode_wave64.1.1024.640 is
    // the case that faulted: its input (4096 B) and weight (368640 B) are both exact page multiples, and a CPU replay of
    // the kernel's index arithmetic reaches exactly the last byte of each and no further, so the faulting read is not in
    // the source's arithmetic - a load the compiler widens at the tail is the remaining candidate, and the pad makes any
    // such read land in this allocation. ggml still sees |size|; pool accounting charges |size| as before.
    static constexpr size_t kTailPadBytes = 256;
    if (size > 0 && !HRX_CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(type_context->device->device), params,
                                                             size + kTailPadBytes, &allocation))) {
        ggml::hrx::onebit::pool_release(size);
        // The allocator refused what the budget admitted: that is the only information this process gets about what the pool can
        // actually serve (ROCr has no "available" query - engine #1502), so shrink the budget and say so. The request still fails
        // here; the point is that the *next* one fails at admission with both numbers.
        size_t free_now = 0, total_now = 0;
        device_free_total(type_context->device, free_now, total_now);
        {
            std::lock_guard<std::mutex> lock(type_context->device->memory_budget_mutex);
            ggml::hrx::onebit::pool_budget_state_t state{
                type_context->device->memory_budget, type_context->device->memory_budget_cap,
                type_context->device->memory_budget_cap_free };
            state = ggml::hrx::onebit::pool_budget_note_refusal(state, size, free_now);
            type_context->device->memory_budget          = state.budget;
            type_context->device->memory_budget_cap      = state.cap;
            type_context->device->memory_budget_cap_free = state.cap_free;
        }
        return nullptr;
    }
    uint8_t * base = reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
    if (host_visible && size > 0) {
        void * mapped = nullptr;
        if (!HRX_CHECK(hrx_buffer_map(allocation, HRX_MAP_READ | HRX_MAP_WRITE, 0, size, &mapped))) {
            hrx_buffer_release(allocation);
            ggml::hrx::onebit::pool_release(size);
            return nullptr;
        }
        base = static_cast<uint8_t *>(mapped);
    }
    const uint64_t generation = g_allocation_generation.fetch_add(1);
    auto *         context    = new (std::nothrow) ggml_backend_hrx_buffer_context{
        type_context->device, allocation, base, generation, generation, direct_host_binding, false,
        0, 0, nullptr,
    };
    if (context == nullptr) {
        if (allocation != nullptr) {
            hrx_buffer_release(allocation);
        }
        ggml::hrx::onebit::pool_release(size);
        return nullptr;
    }
    if (host_visible && allocation != nullptr) {
        context->retained_base = base;
        context->physical_capacity = size;
        type_context->device->host_buffers.add(allocation, base, size, direct_host_binding,
                                               context->identity, context->generation);
    }
    return ggml_backend_buffer_init(buft, buffer_i, context, size);
}



static size_t buffer_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_HRX_ALIGNMENT;
}

static size_t buffer_max_size(ggml_backend_buffer_type_t buft) {
    const size_t budget = static_cast<ggml_backend_hrx_buffer_type_context *>(buft->context)->device->memory_budget;
    const size_t total  = static_cast<ggml_backend_hrx_buffer_type_context *>(buft->context)->device->memory_total;
    return budget == 0 ? total : ggml::hrx::onebit::pool_remaining(budget);
}

static const ggml_backend_buffer_type_i buffer_type_i = {
    buffer_type_name, buffer_alloc, nullptr, buffer_alignment, buffer_max_size, nullptr, nullptr, buffer_type_is_host,
};

static const char * backend_name(ggml_backend_t backend) {
    return static_cast<ggml_backend_hrx_context *>(backend->context)->name.c_str();
}

// Placement report and strict mode (engine #390). The scheduler decides placement, so the placement
// observer is the only point where the full graph and the backend of every node are both known.
// GGML_HRX_STRICT=1 aborts on the first node off HRX. The report is off by default and rides the
// scheduler debug switch: GGML_HRX_REPORT 1 = first graph, 2 = every graph (GGML_SCHED_DEBUG >= 1 also
// turns it on), 0 = off.
static std::atomic<ggml_backend_t> g_placement_observer_backend{ nullptr };

// the scheduler treats these as layout nodes and does not assign a backend to them
static bool placement_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static int placement_report_level() {
    const char * value = std::getenv("GGML_HRX_REPORT");
    if (value != nullptr && value[0] != '\0') {
        return std::atoi(value);
    }
    const char * sched_debug = std::getenv("GGML_SCHED_DEBUG");
    return sched_debug != nullptr && std::atoi(sched_debug) >= 1 ? 1 : 0;
}

// GGML_HRX_REPORT=0 silences the load-time fallback line. Unset does not: a model that loses nodes to the CPU says so once,
// whether or not anyone asked for the placement report (engine #991). A value that is not a number counts as unset, so a typo
// cannot silently hide the line the way atoi() would (=x -> 0 -> quiet).
static bool placement_fallback_quiet() {
    const char * value = std::getenv("GGML_HRX_REPORT");
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    char *       end    = nullptr;
    const long   parsed = std::strtol(value, &end, 10);
    return end != value && *end == '\0' && parsed <= 0;
}

// defined below device registration; the strict-placement report needs the live pool state. Returns false when NEITHER
// source answered and the out-params are a fallback, so a caller can say "unavailable" instead of printing a number it
// did not measure (a manufactured 0.0 GiB in use is the same lie the ceiling exists to prevent).
static bool device_free_total(ggml_backend_hrx_device_context * device_ctx, size_t & free_bytes, size_t & total_bytes);

static void placement_observer(ggml_backend_sched_t sched, ggml_cgraph * graph, void * user_data) {
    const bool strict = environment_flag_enabled("GGML_HRX_STRICT");
    const int  level  = placement_report_level();
    static std::atomic<bool> reported{ false };
    // the load-time fallback line is said once per process, on the first graph that loses a node
    static std::atomic<bool> fallback_reported{ false };
    // Only the first few graphs are inspected for it: the prefill graph and the first decode steps are built immediately, and
    // the default configuration must not pay a per-node lookup on every graph compute for the rest of the run.
    // GGML_HRX_STRICT=1 and GGML_HRX_REPORT>=2 stay the exhaustive probes.
    static std::atomic<int>  fallback_graphs_seen{ 0 };
    constexpr int            kFallbackScanGraphs = 16;
    // The old guard returned whenever no report was asked for, which also silenced the load-time fallback line
    // (engine #991). Keep the cheap exit, but only once that line is either said, deliberately silenced, or out of scan budget.
    // engine#3491: GGML_HRX_PLACEMENT_DETAIL=1 (below) prints each DISTINCT off-HRX table once per process - so a
    // server run shows its prefill and its decode tables without one per decode token - whatever the report level or
    // the quiet switch. A graph the normal guard skips is then scanned for the table alone: no summary, no fallback
    // line.
    static const bool detail = [] {
        const char * env = std::getenv("GGML_HRX_PLACEMENT_DETAIL");
        return env != nullptr && std::atoi(env) > 0;
    }();
    static std::atomic<int> detail_tables{ 0 };
    static std::atomic<int> detail_scans{ 0 };   // graphs scanned for the table alone (bounds the per-token cost)
    constexpr int           kMaxDetailTables = 8;
    constexpr int           kMaxDetailScans  = 64;
    bool                    skip             = false;
    if (!strict) {
        if (level >= 2) {
            // report every graph
        } else if (level == 1) {
            skip = reported.load();
        } else {
            skip = fallback_reported.load() || placement_fallback_quiet() ||
                   fallback_graphs_seen.fetch_add(1) >= kFallbackScanGraphs;
        }
    }
    if (skip && !(detail && detail_tables.load() < kMaxDetailTables && detail_scans.fetch_add(1) < kMaxDetailScans)) {
        return;
    }

    ggml_backend_t hrx                = static_cast<ggml_backend_t>(user_data);
    bool           scheduler_uses_hrx = false;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
        if (ggml_backend_sched_get_backend(sched, i) == hrx) {
            scheduler_uses_hrx = true;
            break;
        }
    }
    if (!scheduler_uses_hrx) {
        return;
    }

    std::vector<int64_t> off_by_op(GGML_OP_COUNT, 0);
    int64_t              off_nodes = 0;
    int64_t              off_unaligned_matmuls = 0;
    int64_t              unaligned_input_size  = 0;
    int64_t              off_by_design         = 0;
    int64_t              off_mapped_weights    = 0;
    // engine#2494: a host-resident source that is NOT a weight. `host_resident_weight()` requires the WEIGHTS usage, so
    // an index/cache/bias/activation kept in host memory was invisible here -- the one state that a GPU cannot read
    // without a mapping, and the one this census could not name.
    int64_t              off_host_nonweight    = 0;
    // engine#2494 review: the classes must PARTITION the off-device nodes -- by design + host-non-weight + neither.
    // Counting only the first two made "the parts sum to the whole" a claim nothing checked, and a counter that is
    // written but never summarised is how a class goes missing from a census without anyone noticing.
    int64_t              off_unexplained       = 0;
    ggml_tensor *        first_off = nullptr;
    ggml_tensor *        first_unexplained = nullptr;
    // engine #3824: unselected forward_select branch nodes off HRX. They never run: reported apart, never strict candidates.
    std::vector<int64_t> inactive_by_op(GGML_OP_COUNT, 0);
    int64_t              off_inactive          = 0;
    // engine#3491: GGML_HRX_PLACEMENT_DETAIL=1 lists the off-HRX nodes grouped by shape, with WHY each group is off:
    // claimed=0 means device_supports_op said no (no matcher, or a claim predicate refuses the shape); claimed=1 means
    // HRX would take the node and the scheduler put it on the CPU anyway (a host-resident source, or a neighbour's
    // split). The op counts above cannot tell the two apart, and they need different fixes.
    std::map<std::string, int64_t> detail_rows;
    const auto describe = [](const ggml_tensor * t) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]", ggml_type_name(t->type),
                      t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
        return std::string(buf);
    };
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * node = graph->nodes[i];
        // the scheduler splits on non-view nodes and does not assign backends to views
        if (placement_view_op(node->op) || ggml_backend_sched_get_tensor_backend(sched, node) == hrx) {
            continue;
        }
        if (!ggml::hrx::placement_node_is_computed(node)) {
            off_inactive++;
            inactive_by_op[node->op]++;
            if (detail) {
                detail_rows[std::string(ggml_op_desc(node)) + " " + describe(node) + " name=" + node->name +
                            " why=inactive-branch"]++;
            }
            continue;
        }
        off_nodes++;
        off_by_op[node->op]++;
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] != nullptr &&
            node->src[0]->ne[0] % 256 != 0) {
            off_unaligned_matmuls++;
            if (unaligned_input_size == 0) {
                unaligned_input_size = node->src[0]->ne[0];
            }
        }
        if (first_off == nullptr) {
            first_off = node;
        }
        // engine#2450: two off-HRX classes are BY DESIGN and must not be read as a misplacement:
        // an unaligned-matmul input (#991: no HRX dense schedule exists for input_size % 256 != 0) and a
        // weight that lives in the loader's file mapping -- ggml must see that buffer as host memory, so
        // the CPU legitimately owns the node that consumes it. Strict mode aborts on a MISPLACEMENT; a
        // placement the code itself calls by design is named instead.
        ggml::hrx::placement_node_facts facts;
        facts.is_matmul   = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
        facts.src0_present = node->src[0] != nullptr;
        facts.src0_ne0     = node->src[0] != nullptr ? node->src[0]->ne[0] : 0;
        for (int s = 0; s < GGML_MAX_SRC && !facts.src_host_weight; ++s) {
            const ggml_tensor * src = node->src[s];
            if (src != nullptr && ggml::hrx::host_weight_is_host_resident(src->view_src != nullptr ? src->view_src : src)) {
                facts.src_host_weight = true;
                off_mapped_weights++;
            }
        }
        const bool by_design = ggml::hrx::placement_node_is_by_design(facts);
        if (detail) {
            bool host_src = facts.src_host_weight;
            std::string key = std::string(ggml_op_desc(node)) + " " + describe(node);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = node->src[s];
                if (src == nullptr) {
                    continue;
                }
                key += " src" + std::to_string(s) + "=" + describe(src);
                const ggml_tensor * root = src->view_src != nullptr ? src->view_src : src;
                host_src = host_src || ggml::hrx::tensor_is_host_resident(root);
            }
            if (node->op == GGML_OP_SOFT_MAX || node->op == GGML_OP_SCALE) {
                // these matchers key on their parameters (softmax_rows takes scale 1 / max_bias 0 only)
                float p0 = 0.0f, p1 = 0.0f;
                std::memcpy(&p0, (const char *) node->op_params, sizeof(float));
                std::memcpy(&p1, (const char *) node->op_params + sizeof(float), sizeof(float));
                char buf[64];
                std::snprintf(buf, sizeof(buf), " params=(%g,%g)", (double) p0, (double) p1);
                key += buf;
            }
            const bool claimed = ggml_backend_supports_op(hrx, node);
            // the reason in plain words: no-matcher (claimed=0: no matcher, or a claim predicate refuses the shape),
            // by-design, host-resident (a source in host memory), split (HRX would take it; the scheduler put it on
            // another backend, e.g. a neighbour's split)
            const char * why = !claimed ? "no-matcher" : by_design ? "by-design" : host_src ? "host-resident" : "split";
            key += std::string(" claimed=") + (claimed ? "1" : "0") + " by_design=" + (by_design ? "1" : "0") +
                   " host_src=" + (host_src ? "1" : "0") + " why=" + why;
            detail_rows[key]++;
        }
        if (by_design) {
            off_by_design++;
        } else {
            off_unexplained++;             // neither by design nor (below) host-non-weight: a candidate for strict mode
            if (first_unexplained == nullptr) {
                first_unexplained = node;
            }
        }
        // engine#2494: counted only for a node that is NOT already explained by design, so the reasons in the census
        // PARTITION the off-device nodes instead of overlapping. A reader who adds the counters up should get the
        // total; two explanations for one node is how a summary stops summing.
        if (!by_design && !facts.src_host_weight) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = node->src[s];
                if (src != nullptr && ggml::hrx::tensor_is_host_resident(src->view_src != nullptr ? src->view_src : src)) {
                    off_host_nonweight++;
                    off_unexplained--;     // explained now; the partition below depends on it
                    if (first_unexplained == node) {
                        first_unexplained = nullptr;   // strict mode must not abort on an explained node
                    }
                    break;   // per node, like the counters above
                }
            }
        }
    }

    if (detail && !detail_rows.empty()) {
        // once per distinct table (a decode step rebuilds the same graph every token)
        static std::mutex       detail_mutex;
        static std::set<std::string> detail_seen;
        std::string             signature;
        for (const auto & [key, count] : detail_rows) {
            signature += std::to_string(count) + " " + key + "\n";
        }
        bool fresh = false;
        {
            std::lock_guard<std::mutex> lock(detail_mutex);
            fresh = detail_seen.insert(signature).second;
        }
        if (fresh && detail_tables.fetch_add(1) < kMaxDetailTables) {
            std::vector<std::pair<int64_t, std::string>> rows;
            for (const auto & [key, count] : detail_rows) {
                rows.emplace_back(count, key);
            }
            std::sort(rows.begin(), rows.end(), [](const auto & l, const auto & r) { return l.first > r.first; });
            // stderr, not GGML_LOG_INFO: the CLI's log sink drops INFO, and this is only ever asked for on purpose
            std::fprintf(stderr, "ggml_hrx placement detail: %zu shape group(s), %" PRId64 " off-HRX node(s)\n",
                         rows.size(), off_nodes);
            for (const auto & [count, key] : rows) {
                std::fprintf(stderr, "ggml_hrx placement detail: %5" PRId64 "  %s\n", count, key.c_str());
            }
        }
    }
    if (skip) {
        return;   // scanned only for the detail table: the normal report and fallback line stay as they were
    }

    // THE PARTS SUM TO THE WHOLE. Every off-device node is by design, host-non-weight, or neither; if that ever fails
    // the census is missing a class, and the summary would under-report without saying so. WARN, not assert: this is
    // a diagnostic path and a broken census must not abort a run it was only describing.
    if (!ggml::hrx::census_partitions(off_by_design, off_host_nonweight, off_unexplained, off_nodes)) {
        GGML_LOG_WARN("%s: census does not partition: %" PRId64 " by design + %" PRId64 " host-non-weight + %" PRId64
                      " neither != %" PRId64 " off-device node(s) -- a class is missing from this census\n", __func__,
                      off_by_design, off_host_nonweight, off_unexplained, off_nodes);
    }

    std::string off_detail;
    for (int op = 0; op < GGML_OP_COUNT; op++) {
        if (off_by_op[op] == 0) {
            continue;
        }
        if (!off_detail.empty()) {
            off_detail += ", ";
        }
        off_detail += ggml_op_name(static_cast<enum ggml_op>(op));
        off_detail += " x " + std::to_string(off_by_op[op]);
    }
    if (off_detail.empty()) {
        off_detail = "none";
    }
    std::string inactive_detail;
    for (int op = 0; op < GGML_OP_COUNT; op++) {
        if (inactive_by_op[op] == 0) {
            continue;
        }
        if (!inactive_detail.empty()) {
            inactive_detail += ", ";
        }
        inactive_detail += ggml_op_name(static_cast<enum ggml_op>(op));
        inactive_detail += " x " + std::to_string(inactive_by_op[op]);
    }
    if (inactive_detail.empty()) {
        inactive_detail = "none";
    }

    // engine#2450: strict refuses a MISPLACEMENT, not a placement the code calls by design. The
    // measured case (Qwen3-0.6B, one token): every off-HRX node was the token-embedding GET_ROWS over a
    // weight in the loader's file mapping, and strict turned that documented default into a load abort
    // (SIGABRT) whose own message attributed the split to the shared GTT pool -- i.e. a refusal that
    // flips with what co-tenants hold. Those nodes are named here; only an unexplained one aborts.
    if (strict && first_unexplained != nullptr) {
        // engine#2450 diagnostic (remove with the fix): WHY is this node unexplained? Print what the observer
        // can actually see per source -- buffer presence and buffer-type name -- because the classification
        // attempt assumed the weight's `buffer` was already the mapped one and it evidently is not.
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = first_unexplained->src[s];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * base = src->view_src != nullptr ? src->view_src : src;
            // engine#2450: print the PREDICATE's own answer, not an inference from the names. The previous
            // run printed ggml_backend_buffer_name(), which is the buffer's name ("CPU_Mapped"), not the
            // buffer type's -- so it could not distinguish "not the mapped type" from "wrong accessor".
            GGML_LOG_ERROR("hrx strict-diag: node '%s' src[%d] '%s' op=%s view_src=%s buffer=%s buf_name=%s buft_name=%s is_host_weight=%d\n",
                           first_unexplained->name, s, src->name != nullptr ? src->name : "?",
                           ggml_op_name(first_unexplained->op), src->view_src != nullptr ? "yes" : "no",
                           base->buffer != nullptr ? "set" : "NULL",
                           base->buffer != nullptr ? ggml_backend_buffer_name(base->buffer) : "-",
                           base->buffer != nullptr ? ggml_backend_buft_name(base->buffer->buft) : "-",
                           (int) ggml::hrx::host_weight_is_host_resident(base));
        }
        // The split is a function of the *shared* GTT pool, which other processes on this APU move, so a strict refusal is
        // not a property of the model or of the build. Without the pool numbers an operator reads "X is not placed on HRX"
        // as a model problem; with them the same line says which state produced the split and that a fallback exists
        // (strict-placement ticket, measured on this box: 37.5 GiB in use serves, 47.5 GiB in use refuses).
        // The pool segment is a STRING, not three %.1f arguments: when neither source answered, printing "0.0 of 120.0 GiB
        // in use" would manufacture the most reassuring possible number at the exact moment the operator is asking whether
        // the box or the model caused the refusal. Unavailable has to be sayable.
        char pool_detail[160] = "state unavailable (neither the driver nor the GTT counters answered)";
        {
            auto * hrx_context = hrx != nullptr ? static_cast<ggml_backend_hrx_context *>(hrx->context) : nullptr;
            if (hrx_context != nullptr && hrx_context->device != nullptr) {
                size_t free_bytes = 0, total_bytes = 0;
                if (device_free_total(hrx_context->device, free_bytes, total_bytes)) {
                    const double gib  = 1024.0 * 1024.0 * 1024.0;
                    const double use  = (double) (total_bytes > free_bytes ? total_bytes - free_bytes : 0) / gib;
                    const double tot  = (double) total_bytes / gib;
                    const double budg = (double) hrx_context->device->memory_budget / gib;
                    std::snprintf(pool_detail, sizeof(pool_detail), "%.1f of %.1f GiB in use, HRX pool budget %.1f GiB", use, tot, budg);
                }
            }
        }
        GGML_ABORT("%s: GGML_HRX_STRICT=1: \"%s\" is %s %s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] and is not placed on HRX; %" PRId64 " of %d nodes off HRX (%s), %d splits. Shared GTT pool: %s - the split follows that pool, so --no-strict-device (or a retry on a quieter box) runs those nodes on the CPU\n",
                   __func__, first_unexplained->name, ggml_op_name(first_unexplained->op), ggml_type_name(first_unexplained->type),
                   first_unexplained->ne[0], first_unexplained->ne[1], first_unexplained->ne[2], first_unexplained->ne[3], off_nodes, graph->n_nodes,
                   off_detail.c_str(), ggml_backend_sched_get_n_splits(sched), pool_detail);
    }

    if (level >= 1) {
        reported.store(true);
        // engine#2450: say WHICH off-HRX nodes are intended. `off_by_design` (a weight in the loader's file mapping, or an
        // unaligned matmul with no HRX dense schedule) is incremented above and feeds the strict decision, but it was never
        // printed -- so the hardware gate's placement row could only compare the raw off-HRX count and failed on a placement
        // this code documents as correct. With the two counts beside the total, the row decides on `unexplained` and a reader
        // of the log can see why: e.g. "2 off HRX (GET_ROWS x 2), 2 by design, 0 unexplained, 2 graph splits".
        GGML_LOG_INFO("%s: placement: %d nodes, %" PRId64 " off HRX (%s), %" PRId64 " by design, %" PRId64
                      " unexplained, %d graph splits, %" PRId64 " inactive-branch node(s) not counted (%s)\n", __func__,
                      graph->n_nodes, off_nodes, off_detail.c_str(), off_by_design, off_nodes - off_by_design,
                      ggml_backend_sched_get_n_splits(sched), off_inactive, inactive_detail.c_str());
    } else if (off_nodes > 0 && !placement_fallback_quiet() && !fallback_reported.exchange(true)) {
        // engine #991: a model whose hidden size is not a multiple of 256 loses its dense matmuls to the CPU by design, and
        // until this line existed the only way to know was GGML_HRX_STRICT=1. Say it once, at load, with the reason.
        // WARN, not INFO: losing nodes to the CPU is a degraded placement state, the same class as the residency guardrail,
        // so it should survive a front-end that keeps warnings and drops info. Note that llama-bench without -v nulls the log
        // callback entirely (llama_log_set -> ggml_log_set), so no ggml line of any severity reaches the terminal there;
        // llama-server/llama-cli print it as usual, and llama-bench prints it with -v.
        std::string reason;
        if (off_unaligned_matmuls > 0) {
            reason = " - " + std::to_string(unaligned_input_size) + " is not a multiple of 256, so " +
                     std::to_string(off_unaligned_matmuls) + " matmuls have no HRX dense schedule (input_size % 256 != 0)";
        }
        // engine#2450: name the other by-design class, so a reader of the census sees why the node is on
        // the CPU instead of concluding the kernel is missing.
        if (off_host_nonweight > 0) {
            reason += " - " + std::to_string(off_host_nonweight) +
                      " node(s) read a source that is host-resident and not a weight (index, cache or bias kept on "
                      "the host), which the GPU cannot dereference without a mapping";
        }
        if (off_mapped_weights > 0) {
            reason += " - " + std::to_string(off_mapped_weights) +
                      " node(s) read a weight that lives in the loader's file mapping, which ggml must see as host memory";
        }
        GGML_LOG_WARN("%s: placement: %" PRId64 " of %d nodes on the CPU (%s)%s\n", __func__, off_nodes, graph->n_nodes,
                      off_detail.c_str(), reason.c_str());
    }
}

static void backend_synchronize(ggml_backend_t backend);

static void backend_free(ggml_backend_t backend) {
    auto * context = static_cast<ggml_backend_hrx_context *>(backend->context);
    backend_synchronize(backend);
    if (environment_flag_enabled("GGML_HRX_LOG_WEIGHT_STATS")) {
        const ggml::hrx::HostWeightCacheStats weights = context->host_weights.stats();
        const ggml::hrx::HostTransferStats transfers = context->host_transfers.stats();
        GGML_LOG_INFO("ggml_hrx: weight_stats materializations=%" PRIu64 " reused=%" PRIu64
                      " uploaded_bytes=%zu live_allocations=%zu live_bytes=%zu"
                      " host_uploads=%" PRIu64 " host_upload_bytes=%zu\n",
                      weights.misses, weights.hits, weights.materialized_bytes, weights.allocation_count,
                      weights.resident_bytes, transfers.uploads, transfers.upload_bytes);
    }
    context->prepared_programs.clear();
    context->graph_programs.clear();
    context->kernel_executables.clear();
    context->transient_arena.clear();
    context->host_weights.clear();
    context->host_transfers.clear();
    hrx_stream_release(context->stream);
    ggml_backend_t registered = backend;
    if (g_placement_observer_backend.compare_exchange_strong(registered, nullptr)) {
        ggml_backend_sched_set_placement_observer(nullptr, nullptr);
    }
    delete context;
    delete backend;
}

static bool synchronous_upload_fallback(ggml_backend_hrx_context * backend,
                                        const void *               source,
                                        hrx_buffer_t               destination,
                                        size_t                     destination_offset,
                                        size_t                     size) {
    const uint64_t fallback = backend->device->synchronous_upload_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (fallback == 0) {
        GGML_LOG_WARN(
            "ggml_hrx: synchronous upload fallback for an unregistered host pointer; use the HRX host "
            "buffer type for asynchronous transfers\n");
    }
    // Compatibility path for arbitrary GGML pointers. Keep the synchronization explicit until a bounded staging ring
    // with transfer retirement is available.
    const ggml::hrx::Status status =
        backend->host_transfers.upload_synchronous(backend->stream, source, destination, destination_offset, size);
    if (!status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status.errors().front().c_str());
        return false;
    }
    return true;
}

static bool synchronous_download_fallback(ggml_backend_hrx_context * backend,
                                          hrx_buffer_t               source,
                                          size_t                     source_offset,
                                          void *                     destination,
                                          size_t                     size) {
    const uint64_t fallback = backend->device->synchronous_download_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (fallback == 0) {
        GGML_LOG_WARN(
            "ggml_hrx: synchronous download fallback for an unregistered host pointer; use the HRX host "
            "buffer type for asynchronous transfers\n");
    }
    // Compatibility path for arbitrary GGML pointers. Keep the synchronization explicit until a bounded staging ring
    // with transfer retirement is available.
    const ggml::hrx::Status status =
        backend->host_transfers.download_synchronous(backend->stream, source, source_offset, destination, size);
    if (!status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status.errors().front().c_str());
        return false;
    }
    return true;
}

static void backend_set_tensor_async(ggml_backend_t backend,
                                     ggml_tensor *  tensor,
                                     const void *   data,
                                     size_t         offset,
                                     size_t         size) {
    auto *                            backend_context = static_cast<ggml_backend_hrx_context *>(backend->context);
    ggml_backend_hrx_buffer_context * context         = nullptr;
    size_t                            tensor_base     = 0;
    ggml_backend_buffer_t buffer = tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
    if (buffer != nullptr && buffer->iface.get_base != ggml_backend_hrx_buffer_base && ggml_backend_buffer_is_host(buffer)) {
        // engine#2393: a host buffer, e.g. the mapped weight buffer of model_buffer_from_mmap
        backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
        return;
    }
    if (!ggml_backend_hrx_tensor_binding(tensor, &context, &tensor_base) || offset > ggml_nbytes(tensor) ||
        size > ggml_nbytes(tensor) - offset) {
        GGML_LOG_ERROR("%s: invalid HRX tensor upload\n", __func__);
        return;
    }
    const bool retained_host = context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
    if (retained_host) {
        backend_synchronize(backend);
        buffer_set(tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer,
                   tensor, data, offset, size);
        return;
    }
    ggml::hrx::HostBufferRef source = backend_context->device->host_buffers.find(data, size);
    if (source.valid()) {
        // Registered host buffers can participate directly in the stream command buffer.
        HRX_CHECK(hrx_stream_copy_buffer(backend_context->stream, source.buffer(), source.offset(), context->buffer,
                                         tensor_base + offset, size));
    } else {
        synchronous_upload_fallback(backend_context, data, context->buffer, tensor_base + offset, size);
    }
}

static void backend_get_tensor_async(ggml_backend_t      backend,
                                     const ggml_tensor * tensor,
                                     void *              data,
                                     size_t              offset,
                                     size_t              size) {
    auto *                            backend_context = static_cast<ggml_backend_hrx_context *>(backend->context);
    ggml_backend_hrx_buffer_context * context         = nullptr;
    size_t                            tensor_base     = 0;
    ggml_backend_buffer_t buffer = tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
    if (buffer != nullptr && buffer->iface.get_base != ggml_backend_hrx_buffer_base && ggml_backend_buffer_is_host(buffer)) {
        // engine#2393: a host buffer, e.g. the mapped weight buffer of model_buffer_from_mmap
        backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
        return;
    }
    if (!ggml_backend_hrx_tensor_binding(tensor, &context, &tensor_base) || offset > ggml_nbytes(tensor) ||
        size > ggml_nbytes(tensor) - offset) {
        GGML_LOG_ERROR("%s: invalid HRX tensor download\n", __func__);
        return;
    }
    const bool retained_host = context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
    if (retained_host) {
        backend_synchronize(backend);
        buffer_get(tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer,
                   tensor, data, offset, size);
        return;
    }
    ggml::hrx::HostBufferRef destination = backend_context->device->host_buffers.find(data, size);
    if (destination.valid()) {
        // Registered host buffers can participate directly in the stream command buffer.
        HRX_CHECK(hrx_stream_copy_buffer(backend_context->stream, context->buffer, tensor_base + offset,
                                         destination.buffer(), destination.offset(), size));
    } else {
        synchronous_download_fallback(backend_context, context->buffer, tensor_base + offset, data, size);
    }
}

static bool backend_copy_tensor_async(ggml_backend_t      backend_src,
                                      ggml_backend_t      backend_dst,
                                      const ggml_tensor * source,
                                      ggml_tensor *       destination) {
    auto * destination_backend = static_cast<ggml_backend_hrx_context *>(backend_dst->context);
    ggml_backend_hrx_buffer_context * destination_context = nullptr;
    size_t                            destination_offset  = 0;
    if (!ggml_backend_hrx_tensor_binding(destination, &destination_context, &destination_offset)) {
        return false;
    }
    ggml_backend_hrx_buffer_context * source_context = nullptr;
    size_t                            source_offset  = 0;
    const size_t                      size           = ggml_nbytes(source);
    if (ggml_backend_hrx_tensor_binding(source, &source_context, &source_offset)) {
        if (source_context->device != destination_context->device) {
            return false;
        }
        const bool source_host = source_context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
        const bool destination_host = destination_context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
        const bool touches_retained_host = source_host || destination_host;
        if (touches_retained_host) {
            ggml_backend_synchronize(backend_src);
            if (backend_dst != backend_src) {
                ggml_backend_synchronize(backend_dst);
            }
            ggml_backend_buffer_t destination_buffer =
                destination->view_src != nullptr ? destination->view_src->buffer : destination->buffer;
            return buffer_copy(destination_buffer, source, destination);
        }
        return HRX_CHECK(hrx_stream_copy_buffer(destination_backend->stream, source_context->buffer, source_offset,
                                                destination_context->buffer, destination_offset, size));
    }
    ggml_backend_buffer_t source_buffer = source->view_src != nullptr ? source->view_src->buffer : source->buffer;
    if (source_buffer != nullptr && ggml_backend_buffer_is_host(source_buffer)) {
        const bool destination_host = destination_context->base != reinterpret_cast<uint8_t *>(GGML_HRX_FAKE_PTR_BASE);
        if (destination_host) {
            ggml_backend_synchronize(backend_src);
            if (backend_dst != backend_src) {
                ggml_backend_synchronize(backend_dst);
            }
            ggml_backend_buffer_t destination_buffer =
                destination->view_src != nullptr ? destination->view_src->buffer : destination->buffer;
            buffer_set(destination_buffer, destination, source->data, 0, size);
            return true;
        }
        return synchronous_upload_fallback(destination_backend, source->data, destination_context->buffer,
                                           destination_offset, size);
    }
    return false;
}

static void backend_synchronize(ggml_backend_t backend) {
    auto * context = static_cast<ggml_backend_hrx_context *>(backend->context);
    static thread_local ggml::hrx::WaitHistory synchronize_wait_history;
    if (HRX_CHECK(ggml::hrx::stream_synchronize_sleeping(context->stream, synchronize_wait_history))) {
        context->graph_replay_state.mark_stream_synchronized();
    }
}

static const char * status_first_error(const ggml::hrx::Status & status) {
    return status.errors().empty() ? "HRX graph execution failed without a recorded reason" :
                                     status.errors().front().c_str();
}

static enum ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto *                                context  = static_cast<ggml_backend_hrx_context *>(backend->context);
    const ggml::hrx::GraphExecutor        executor = ggml::hrx::GraphExecutor(*context);
    const ggml::hrx::GraphExecutionResult result   = executor.execute(*graph);
    // engine #1618: a resource failure must not leave this backend as a generic failure. llama.cpp maps ALLOC_FAILED to
    // its own -2 and FAILED to -3, and the server prints one sentence for "out of memory" and another for "Compute error"
    // - so without this classification a host-memory allocation the pool could not serve reads to the client as a kernel
    // fault, which is what made #1618 look like a flash-attention defect for a day.
    enum ggml_status code = result.success() ? GGML_STATUS_SUCCESS
                                             : ggml::hrx::failure_status(result.status.errors(), result.code);
    if (!result.success()) {
        // Print the LAST reason: a matcher that declined also logs why, and those lines come first, so
        // errors().front() named a matcher while the graph failed on the node left without a dispatch
        // (2026-10-20 census: a q8_0 KV cache printed the qwen postprocess refusal for a graph that broke
        // on another node). The earlier reasons follow, bounded, for context.
        const std::vector<std::string> & reasons = result.status.errors();
        // The classification above reads the WHOLE set, while the headline below prints the last reason. When the two differ,
        // a resource failure would return ALLOC_FAILED while the log's first sentence points at a dispatch decision - the
        // same "the log knew, the client did not" split in miniature (engine #1618 review), so print the classifying message
        // as the headline and keep the rest as context.
        if (const std::string * suspicious = ggml::hrx::failure_unmatched_allocation(reasons)) {
            GGML_LOG_WARN("%s: an allocation-looking failure did not match the resource needles, so it is reported as a "
                          "compute failure: %s (extend kResourceNeedles if this is an out-of-memory status)\n", __func__,
                          suspicious->c_str());
        }
        const std::string * classifying = nullptr;
        for (const std::string & reason : reasons) {
            if (ggml::hrx::failure_looks_like_allocation({ reason })) {
                classifying = &reason;
            }
        }
        if (classifying != nullptr && !reasons.empty() && classifying != &reasons.back()) {
            GGML_LOG_ERROR("%s: %s\n", __func__, classifying->c_str());
        }
        if (reasons.empty()) {
            GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(result.status));
        } else {
            GGML_LOG_ERROR("%s: %s\n", __func__, reasons.back().c_str());
            const size_t shown = std::min<size_t>(reasons.size() - 1, 4);
            for (size_t i = 0; i < shown; ++i) {
                GGML_LOG_ERROR("%s: also: %s\n", __func__, reasons[i].c_str());
            }
            if (reasons.size() - 1 > shown) {
                GGML_LOG_ERROR("%s: (and %zu more reasons)\n", __func__, reasons.size() - 1 - shown);
            }
        }
    }
    return code;
}

static const ggml_backend_i backend_i = {
    backend_name,
    backend_free,
    backend_set_tensor_async,
    backend_get_tensor_async,
    nullptr,
    nullptr,
    backend_copy_tensor_async,
    backend_synchronize,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    graph_compute,
    nullptr,
    nullptr,
    nullptr,
};

static const char * device_name(ggml_backend_dev_t device) {
    return device_context(device)->name.c_str();
}

static const char * device_description(ggml_backend_dev_t device) {
    return device_context(device)->description.c_str();
}

// GTT free and total as the driver sees them. hrx_device_memory_info is the proper source but the AMDGPU HAL does
// not report availability (libhrx: "did not provide available memory in its observation"), so the driver's own
// counters are the fallback - and they are the only cross-process view, which is what the #680 ceiling needs.
static bool device_free_total(ggml_backend_hrx_device_context * device_ctx, size_t & free_bytes, size_t & total_bytes) {
    size_t hal_free  = 0;
    size_t hal_total = 0;
    if (hrx_status_is_ok(hrx_device_memory_info(device_ctx->device, &hal_free, &hal_total)) && hal_total != 0) {
        free_bytes  = hal_free;
        total_bytes = hal_total;
        return true;
    }
    size_t gtt_total = 0;
    size_t gtt_used  = 0;
    if (ggml::hrx::onebit::gtt_counters(gtt_total, gtt_used) && gtt_total != 0) {
        total_bytes = gtt_total;
        free_bytes  = gtt_total > gtt_used ? gtt_total - gtt_used : 0;
        return true;
    }
    free_bytes  = device_ctx->memory_total;
    total_bytes = device_ctx->memory_total;
    return false;
}

static void device_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    auto * device_ctx  = device_context(device);
    size_t free_bytes  = device_ctx->memory_total;
    size_t total_bytes = device_ctx->memory_total;
    // Report what the device really has free, not memory_total: a scheduler that is told the whole 120 GiB is
    // available cannot refuse or degrade a launch that does not fit (engine #680).
    device_free_total(device_ctx, free_bytes, total_bytes);
    if (device_ctx->memory_budget_cap != 0) {
        // This is the one place the pool is already observed, so it is where a cap is refuted or confirmed (engine #1502 review):
        // the whole rule lives in pool_budget_observe() so it can be tested without a device.
        std::lock_guard<std::mutex> lock(device_ctx->memory_budget_mutex);
        ggml::hrx::onebit::pool_budget_state_t state{
            device_ctx->memory_budget, device_ctx->memory_budget_cap, device_ctx->memory_budget_cap_free };
        state                       = ggml::hrx::onebit::pool_budget_observe(device_ctx->memory_total, free_bytes,
                                                                           ggml::hrx::onebit::pool_allocated(), state);
        device_ctx->memory_budget      = state.budget;
        device_ctx->memory_budget_cap  = state.cap;
        device_ctx->memory_budget_cap_free = state.cap_free;
    }
    if (device_ctx->memory_budget != 0) {
        const size_t remaining = ggml::hrx::onebit::pool_remaining(device_ctx->memory_budget);
        free_bytes             = free_bytes < remaining ? free_bytes : remaining;
    }
    *free  = free_bytes;
    *total = total_bytes != 0 ? total_bytes : device_ctx->memory_total;
}

static enum ggml_backend_dev_type device_type(ggml_backend_dev_t device) {
    GGML_UNUSED(device);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void device_props(ggml_backend_dev_t device, ggml_backend_dev_props * props) {
    props->name        = device_name(device);
    props->description = device_description(device);
    device_memory(device, &props->memory_free, &props->memory_total);
    props->type      = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id = nullptr;
    props->caps      = { true, true, ggml::hrx::model_buffer_from_mmap_enabled(), false };
    props->caps.mmap_support = ggml::hrx::model_buffer_from_mmap_enabled();  // engine #856 switch, as buffer_from_host_ptr
}

static ggml_backend_t device_init(ggml_backend_dev_t device, const char * parameters) {
    GGML_UNUSED(parameters);
    auto *       device_ctx = device_context(device);
    hrx_stream_t stream     = nullptr;
    // A stream is created on a queue now; device_ctx->queue is the device's compute queue (see backend-context.h).
    if (!HRX_CHECK(hrx_stream_create(device_ctx->queue, 0, &stream))) {
        return nullptr;
    }
    auto * context = new (std::nothrow) ggml_backend_hrx_context;
    if (context != nullptr) {
        context->device = device_ctx;
        context->stream = stream;
        context->name   = device_ctx->name;
    }
    auto * backend = context != nullptr ? new (std::nothrow)
                                              ggml_backend{ ggml_backend_hrx_guid(), backend_i, device, context } :
                                          nullptr;
    if (backend == nullptr) {
        delete context;
        hrx_stream_release(stream);
    } else {
        g_placement_observer_backend.store(backend);
        ggml_backend_sched_set_placement_observer(placement_observer, backend);
    }
    return backend;
}

static ggml_backend_buffer_type_t device_buffer_type(ggml_backend_dev_t device) {
    return &device_context(device)->buft;
}

static ggml_backend_buffer_type_t device_host_buffer_type(ggml_backend_dev_t device) {
    return &device_context(device)->host_buft;
}

static bool eager_capability_declared(enum ggml_op op) {
    switch (op) {
        // The scheduler probes preallocated weight tensors as NONE operations when deciding whether their buffer type is
        // usable by this backend. Fused ops are declared here so graph-claim can validate the full dispatch pattern.
        // This list is placement capability only. Whether a node runs here is decided by device_supports_op, and the
        // per-op claim in fused-context-claim.h bounds each fused op by the token count its matchers execute
        // (ubatch-token-limits.h). A claim past those bounds leaves a node with no dispatch and fails the whole
        // graph, which is what made every qwen35 prompt batch above 512 tokens return -3 (engine #389).
        case GGML_OP_NONE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ARGSORT:
        case GGML_OP_CLAMP:
        case GGML_OP_CONCAT:
        case GGML_OP_CONT:
        case GGML_OP_PAD:   // engine#3577: common.pad_tail_f32; the registry decides each node
        case GGML_OP_CPY:
        case GGML_OP_DIV:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_GET_ROWS:
        case GGML_OP_GLU:
        case GGML_OP_L2_NORM:
        case GGML_OP_MUL:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_NORM:
        case GGML_OP_PERMUTE:
        case GGML_OP_REPEAT:  // broadcast-only, through the strided copy (dispatch-small-rows.cpp)
        case GGML_OP_RESHAPE:
        case GGML_OP_RMS_NORM:
        case GGML_OP_ROPE:
        case GGML_OP_SCALE:
        case GGML_OP_SET_ROWS:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_UNARY:
        case GGML_OP_UPSCALE:  // bilinear only, common/dispatch-upscale.cpp (engine#3549)
        case GGML_OP_IM2COL:   // 2-D f32 -> f16 only, common/dispatch-im2col.cpp (engine#3549)
        case GGML_OP_VIEW:
            return true;
        default:
            return ggml::hrx::hip_eager_op_declared(op);  // ops a HIP matcher declared (hip/hip-capabilities.h)
    }
}

static bool zero_output_elision_safe_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_DUP:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CUMSUM:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_CONCAT:
        case GGML_OP_SILU_BACK:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
        case GGML_OP_SCALE:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_GET_ROWS:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
        case GGML_OP_ADD_REL_POS:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_LIGHTNING_INDEXER:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_UNARY:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_GLU:
            return true;
        default:
            return false;
    }
}

static bool zero_output_elision_supported(const ggml_tensor * op) {
    return op != nullptr && (ggml_nelements(op) == 0 || ggml_nbytes(op) == 0) && zero_output_elision_safe_op(op->op);
}

struct TensorStorageRange {
    const ggml_tensor * root   = nullptr;
    size_t              offset = 0;
    size_t              size   = 0;
    bool                valid  = false;
};

static TensorStorageRange tensor_storage_range(const ggml_tensor * tensor) {
    TensorStorageRange range;
    if (tensor == nullptr) {
        return range;
    }
    range.size = ggml_nbytes(tensor);
    while (tensor->view_src != nullptr) {
        if (range.offset > std::numeric_limits<size_t>::max() - tensor->view_offs) {
            return {};
        }
        range.offset += tensor->view_offs;
        tensor = tensor->view_src;
    }
    range.root  = tensor;
    range.valid = true;
    return range;
}

static TensorStorageRange tensor_storage_range(const ggml_tensor * tensor, size_t size) {
    TensorStorageRange range = tensor_storage_range(tensor);
    if (range.valid) {
        range.size = size;
    }
    return range;
}

static bool tensor_storage_exactly_overlaps(const TensorStorageRange & lhs, const TensorStorageRange & rhs) {
    return lhs.root == rhs.root && lhs.offset == rhs.offset && lhs.size == rhs.size;
}

static bool tensor_storage_ranges_disjoint(const TensorStorageRange & lhs, const TensorStorageRange & rhs) {
    if (lhs.root != rhs.root) {
        return true;
    }
    if (lhs.offset > std::numeric_limits<size_t>::max() - lhs.size ||
        rhs.offset > std::numeric_limits<size_t>::max() - rhs.size) {
        return false;
    }
    return lhs.offset + lhs.size <= rhs.offset || rhs.offset + rhs.size <= lhs.offset;
}

static bool scale_storage_is_safe(const ggml_tensor * input, const ggml_tensor * output) {
    const TensorStorageRange input_range  = tensor_storage_range(input);
    const TensorStorageRange output_range = tensor_storage_range(output);
    if (!input_range.valid || !output_range.valid) {
        return false;
    }
    return tensor_storage_exactly_overlaps(input_range, output_range) ||
           tensor_storage_ranges_disjoint(input_range, output_range);
}

static bool binary_output_storage_is_safe(const ggml_tensor * lhs, const ggml_tensor * rhs, const ggml_tensor * output) {
    const TensorStorageRange lhs_range    = tensor_storage_range(lhs);
    const TensorStorageRange rhs_range    = tensor_storage_range(rhs);
    const TensorStorageRange output_range = tensor_storage_range(output);
    if (!lhs_range.valid || !rhs_range.valid || !output_range.valid) {
        return false;
    }
    return tensor_storage_ranges_disjoint(lhs_range, output_range) &&
           tensor_storage_ranges_disjoint(rhs_range, output_range);
}

static bool binary_output_storage_is_safe(const ggml_tensor * lhs,
                                          size_t              lhs_byte_count,
                                          const ggml_tensor * rhs,
                                          size_t              rhs_byte_count,
                                          const ggml_tensor * output) {
    const TensorStorageRange lhs_range    = tensor_storage_range(lhs, lhs_byte_count);
    const TensorStorageRange rhs_range    = tensor_storage_range(rhs, rhs_byte_count);
    const TensorStorageRange output_range = tensor_storage_range(output);
    if (!lhs_range.valid || !rhs_range.valid || !output_range.valid) {
        return false;
    }
    return tensor_storage_ranges_disjoint(lhs_range, output_range) &&
           tensor_storage_ranges_disjoint(rhs_range, output_range);
}

static bool tensor_has_positive_shape(const ggml_tensor * tensor) {
    if (tensor == nullptr || ggml_nelements(tensor) <= 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return false;
        }
    }
    return true;
}

static bool tensor_has_packed_f32_layout(const ggml_tensor * tensor) {
    if (tensor == nullptr) {
        return false;
    }
    size_t expected_stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->nb[i] != expected_stride) {
            return false;
        }
        expected_stride *= static_cast<size_t>(tensor->ne[i]);
    }
    return true;
}

static bool tensor_has_strided_f32_layout(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->nb[0] != sizeof(float)) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (tensor->nb[i] % sizeof(float) != 0) {
            return false;
        }
    }
    return true;
}

static bool tensor_storage_span_bytes(const ggml_tensor * tensor, size_t & byte_count) {
    if (!tensor_has_strided_f32_layout(tensor)) {
        return false;
    }
    size_t max_offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return false;
        }
        const size_t extent = static_cast<size_t>(tensor->ne[i] - 1);
        if (extent != 0 && tensor->nb[i] > std::numeric_limits<size_t>::max() / extent) {
            return false;
        }
        const size_t dim_offset = extent * tensor->nb[i];
        if (max_offset > std::numeric_limits<size_t>::max() - dim_offset) {
            return false;
        }
        max_offset += dim_offset;
    }
    if (max_offset > std::numeric_limits<size_t>::max() - sizeof(float)) {
        return false;
    }
    byte_count = max_offset + sizeof(float);
    return true;
}

static bool tensor_broadcastable_to(const ggml_tensor * source, const ggml_tensor * output) {
    if (source == nullptr || output == nullptr) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (source->ne[i] != output->ne[i] && source->ne[i] != 1) {
            return false;
        }
    }
    return true;
}

static bool binary_kind_allows_broadcast(ggml::hrx::BinaryKind kind,
                                         const ggml_tensor *   lhs,
                                         const ggml_tensor *   rhs,
                                         const ggml_tensor *   output) {
    const bool lhs_full = ggml_are_same_shape(lhs, output);
    const bool rhs_full = ggml_are_same_shape(rhs, output);
    if (!tensor_broadcastable_to(lhs, output) || !tensor_broadcastable_to(rhs, output) || (!lhs_full && !rhs_full)) {
        return false;
    }

    switch (kind) {
        case ggml::hrx::BinaryKind::Add:
        case ggml::hrx::BinaryKind::Mul:
            return true;
        case ggml::hrx::BinaryKind::Sub:
        case ggml::hrx::BinaryKind::Div:
            return lhs_full;
        case ggml::hrx::BinaryKind::SwiGLU:
        case ggml::hrx::BinaryKind::GeGLU:
        case ggml::hrx::BinaryKind::RegLU:
        case ggml::hrx::BinaryKind::GeGLUErf:
        case ggml::hrx::BinaryKind::GeGLUQuick:
            return lhs_full && rhs_full;
    }
    return false;
}

static bool supported_binary_f32_tensor(const ggml_tensor * op) {
    if (op == nullptr || op->src[0] == nullptr || op->src[1] == nullptr) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!tensor_has_positive_shape(op)) {
        return false;
    }
    if (!ggml_is_contiguous(op) || !tensor_has_packed_f32_layout(op) || op->view_src != nullptr) {
        return false;
    }
    size_t lhs_byte_count = 0;
    size_t rhs_byte_count = 0;
    if (!tensor_storage_span_bytes(op->src[0], lhs_byte_count) ||
        !tensor_storage_span_bytes(op->src[1], rhs_byte_count)) {
        return false;
    }
    if (!binary_output_storage_is_safe(op->src[0], lhs_byte_count, op->src[1], rhs_byte_count, op)) {
        return false;
    }

    ggml::hrx::BinaryKind binary_kind;
    if (!ggml::hrx::import_binary_kind(*op, binary_kind)) {
        return false;
    }

    if (!ggml::hrx::binary_kind_supported(binary_kind)) {
        return false;
    }

    if ((!ggml_are_same_shape(op->src[0], op) || !ggml_are_same_shape(op->src[1], op)) &&
        (!ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op->src[1]) ||
         !tensor_has_packed_f32_layout(op->src[0]) || !tensor_has_packed_f32_layout(op->src[1]))) {
        return false;
    }

    if (!binary_kind_allows_broadcast(binary_kind, op->src[0], op->src[1], op)) {
        return false;
    }

    // engine#3521: the kernel the matcher picks declares a range for every one of these values; past it the node
    // must stay off HRX (it used to be claimed and come back as 0 generated tokens).
    ggml::hrx::binary_launch_facts fit;
    fit.element_count = static_cast<uint64_t>(ggml_nelements(op));
    for (int i = 0; i < 3; ++i) {
        fit.ne[i] = static_cast<uint64_t>(op->ne[i]);
    }
    if (ggml_are_same_shape(op->src[0], op) && ggml_are_same_shape(op->src[1], op)) {
        for (int i = 0; i < 3; ++i) {
            fit.src0_stride[i] = op->src[0]->nb[i + 1] / sizeof(float);
            fit.src1_stride[i] = op->src[1]->nb[i + 1] / sizeof(float);
        }
        fit.src0_span = lhs_byte_count / sizeof(float);
        fit.src1_span = rhs_byte_count / sizeof(float);
        return ggml::hrx::binary_launch_fits(fit, ggml::hrx::kBinaryF32MaxElements);
    }
    fit.src0_span = static_cast<uint64_t>(ggml_nelements(op->src[0]));
    fit.src1_span = static_cast<uint64_t>(ggml_nelements(op->src[1]));
    return ggml::hrx::binary_launch_fits(fit, ggml::hrx::kBinaryBcF32MaxElements);
}

static bool supported_scale_f32_tensor(const ggml_tensor * op) {
    return op != nullptr && op->op == GGML_OP_SCALE && op->src[0] != nullptr && op->type == GGML_TYPE_F32 &&
           op->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(op, op->src[0]) && tensor_has_positive_shape(op) &&
           ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) && tensor_has_packed_f32_layout(op) &&
           tensor_has_packed_f32_layout(op->src[0]) && scale_storage_is_safe(op->src[0], op) &&
           static_cast<uint64_t>(ggml_nelements(op)) <= ggml::hrx::kElementwiseF32MaxElements;   // engine#3521: the kernel's assume
}

static bool supported_repeat_scalar_3d_f32_tensor(const ggml_tensor * op) {
    const bool is_repeat = op != nullptr && op->op == GGML_OP_REPEAT;
    const bool has_source = is_repeat && op->src[0] != nullptr;
    if (!has_source) {
        return false;
    }

    const ggml_tensor * source = op->src[0];
    const bool has_types = source->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
    const bool has_source_shape = source->ne[0] == 1 && source->ne[1] == 128 &&
                                  source->ne[2] == 1 && source->ne[3] == 1;
    const bool has_repeat_shape = op->ne[0] == 1 && op->ne[1] == 128 && op->ne[2] >= 1 &&
                                  op->ne[2] <= 2048 && op->ne[3] == 1;
    const bool has_layout = ggml_is_contiguous(source) && ggml_is_contiguous(op);
    return has_types && has_source_shape && has_repeat_shape && has_layout;
}

static bool supported_qwen_attention_projection_get_rows_tensor(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_GET_ROWS || op->src[0] == nullptr || op->src[1] == nullptr ||
        op->src[0]->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 ||
        op->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0]) ||
        !ggml_is_contiguous(op->src[1]) || op->ne[0] != op->src[0]->ne[0] || op->ne[1] <= 0 ||
        op->src[1]->ne[0] != op->ne[1] || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    return true;
}

// engine#3521: a same-shape contiguous f32 ADD claimed by the fused predicates below still runs on ggml_binary_f32
// when no fused matcher takes it, so it must fit that kernel's declared range. Without this, a KQ-shaped ADD past
// 2^29 (Inkling-2-Mini at n_kv 44,032: 44032 x 512 x 24 = 541,065,216) was declined by supported_binary_f32_tensor,
// claimed here (its input is a MUL_MAT), and failed at graph_compute ("unsupported HRX node", Compute error) instead
// of running on the CPU. Same-shape and contiguous, so every stride and span is at most the element count.
static bool same_shape_add_within_binary_range(const ggml_tensor * op) {
    const int64_t n = ggml_nelements(op);
    return n >= 1 && static_cast<uint64_t>(n) <= ggml::hrx::kBinaryF32MaxElements;
}

static bool supported_qwen_attention_residual_add_tensor(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_ADD || op->src[0] == nullptr || op->src[1] == nullptr ||
        op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0]) || !ggml_is_contiguous(op->src[1]) ||
        !ggml_are_same_shape(op, op->src[0]) || !ggml_are_same_shape(op, op->src[1]) ||
        !same_shape_add_within_binary_range(op)) {
        return false;
    }

    return op->src[0]->op == GGML_OP_GET_ROWS || op->src[1]->op == GGML_OP_GET_ROWS ||
           op->src[0]->op == GGML_OP_MUL_MAT || op->src[1]->op == GGML_OP_MUL_MAT;
}

static bool supported_qwen_routed_ffn_reduce_add_tensor(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_ADD || op->src[0] == nullptr || op->src[1] == nullptr ||
        op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(op) || !ggml_are_same_shape(op, op->src[0]) || !ggml_are_same_shape(op, op->src[1]) ||
        op->ne[0] != 2048 || op->ne[3] != 1 || !same_shape_add_within_binary_range(op) ||
        !((op->ne[1] > 0 && op->ne[2] == 1) || (op->ne[1] == 1 && op->ne[2] > 0))) {
        return false;
    }

    return op->src[0]->op == GGML_OP_VIEW || op->src[1]->op == GGML_OP_VIEW || op->src[0]->op == GGML_OP_ADD ||
           op->src[1]->op == GGML_OP_ADD;
}

static bool supported_unary_f32_tensor(const ggml_tensor * op) {
    if (op == nullptr || op->src[0] == nullptr || op->type != GGML_TYPE_F32 || op->src[0]->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(op, op->src[0]) || !ggml_is_contiguous(op) || !ggml_is_contiguous(op->src[0])) {
        return false;
    }

    // engine#3521: ggml_unary_f32 assumes at most kElementwiseF32MaxElements; past it the node stays off HRX
    if (static_cast<uint64_t>(ggml_nelements(op)) > ggml::hrx::kElementwiseF32MaxElements) {
        return false;
    }

    ggml::hrx::UnaryKind unary_kind;
    if (!ggml::hrx::import_unary_kind(*op, unary_kind)) {
        return false;
    }

    return ggml::hrx::unary_kind_supported(unary_kind);
}

static bool supported_full_max_pool_1d_f32_tensor(const ggml_tensor * op) {
    if (op == nullptr) {
        return false;
    }
    const bool pool_op = op->op == GGML_OP_POOL_1D;
    const bool has_input = op->src[0] != nullptr;
    const bool pool_with_input = pool_op && has_input;
    if (!pool_with_input) {
        return false;
    }

    const ggml_tensor * input = op->src[0];
    const bool f32_values = input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
    const bool contiguous_values = ggml_is_contiguous(input) && ggml_is_contiguous(op);
    const bool full_row = op->ne[0] == 1 && input->ne[0] == ggml_get_op_params_i32(op, 1);
    const bool matching_rows = input->ne[1] == op->ne[1] && input->ne[2] == op->ne[2] &&
                               input->ne[3] == op->ne[3];
    const bool max_pool = ggml_get_op_params_i32(op, 0) == GGML_OP_POOL_MAX;
    const bool exact_window = ggml_get_op_params_i32(op, 2) == input->ne[0] &&
                              ggml_get_op_params_i32(op, 3) == 0;
    const bool bounded_width = input->ne[0] > 0 && input->ne[0] <= 32768;
    const bool bounded_rows = ggml_nelements(op) > 0 && ggml_nelements(op) <= 1048576;
    const bool bounded_input = ggml_nelements(input) <= 134217728;
    const bool bounded = bounded_width && bounded_rows && bounded_input;
    return f32_values && contiguous_values && full_row && matching_rows && max_pool && exact_window && bounded;
}

// HOW A NODE EARNS ITS PLACEMENT, and there are THREE mechanisms in this function with no marker between them
// (engine#2639, which is engine#2146 arriving through a shape rather than a name):
//
//   1. DECLINED BY NAME, below: GET_ROWS (batched IQ3_S sources; the dispatch matchers have shape conditions the
//      capability list cannot see), MUL_MAT_ID (mul_mat_id_requires_cpu), TOP_K (hip_top_k_tensor_supported),
//      ARGSORT (small_rows_argsort_tensor_supported). Each exists because a MATCHER disagreed with a claim, and each
//      therefore encodes a property of a matcher that lives in another file.
//   2. GUARDED BY A PREDICATE, through supported_*_tensor(op): binary, unary, scale, repeat_scalar_3d, full_max_pool_1d,
//      and the qwen_* fused forms. These check the OP AND THE TENSORS, and they cover families rather than single ops
//      (supported_unary_f32_tensor covers every unary op, supported_binary_f32_tensor every binary one).
//   3. BARE CAPABILITY: eager_capability_declared(op->op) on its own, for everything else. This is where a new kernel
//      must be wired in explicitly -- if the matcher for an op has any condition the capability list does not, that
//      condition belongs here, or the scheduler keeps the node on HRX with no dispatch and the graph fails with
//      "unsupported HRX node" (the registry header states the same rule for GGML_HRX_DISABLE_DISPATCH).
//
// A reader adding a kernel cannot tell from this function which of the three applies to their op, which is why a fifth
// by-name decline keeps being written. The durable fix is to ask the registered DispatchMatch instead of maintaining
// this list (see dispatch-registry.h: DispatchRegistry::match + find_dispatch_registry); that needs a per-graph context
// question and a re-entrancy guard settled first, so this map is the cheap half of it.
static bool device_supports_op(ggml_backend_dev_t device, const ggml_tensor * op) {
    if (op == nullptr) {
        return false;
    }
    if (!ggml::hrx::moe_tail_claimable(device, op)) {
        return false;
    }
    // GET_ROWS: one predicate, two callers (engine#2704). #408 settled WHICH requirement to state -- source contiguity,
    // derived from each matcher's predicate rather than from the file -- and why the clause must not be extended to the
    // ids or the output as a conjunction: match_get_rows_scalar_3d_f32 admits strided ids on purpose (route_stride is
    // ids->nb[1] / 4), so a flat `ids contiguous` would refuse a path that dispatches.
    //
    // That is a two-form problem, not a one-condition problem, so it is no longer stated here at all. The facts are
    // built once (dispatch_registration/common/dispatch-get-rows-support.h), each form is a named predicate its own
    // matcher calls, and this line asks the union: can SOME form execute this node. Both contiguities that #408 warned
    // about are therefore safe to add: a strided ids keeps its claim through the route-table form, and a strided output
    // (which no form accepts) falls back to the CPU instead of failing the graph with "unsupported HRX node".
    //
    // What is NOT moved here: the conditions that need the graph (a supported hidden size, a token-count bound, an exact
    // id span, a 3-D output only one fused pattern serves). Those stay in the matchers, and the tail of this function
    // covers them -- it asks the registry (can_execute_standalone_op_as_graph -> DispatchScheduler::supports_node), so
    // declining them here would refuse paths that do dispatch. Measured at engine#2704: an F16 destination gets no
    // standalone dispatch (the tail refuses it), a 3-D destination gets one (the tail claims it, correctly).
    if (op->op == GGML_OP_GET_ROWS && op->src[0] != nullptr) {
        ggml::hrx::get_rows_tensor_facts facts;
        facts.src_contiguous   = ggml_is_contiguous(op->src[0]);
        facts.ids_contiguous   = op->src[1] == nullptr || ggml_is_contiguous(op->src[1]);
        facts.ids_column_table = op->src[1] != nullptr && op->src[1]->nb[0] == sizeof(int32_t) &&
                                 op->src[1]->nb[1] % sizeof(int32_t) == 0;
        facts.out_contiguous   = ggml_is_contiguous(op);
        facts.src_type         = static_cast<int32_t>(op->src[0]->type);
        facts.src_ne2          = op->src[0]->ne[2];
        facts.src_ne3          = op->src[0]->ne[3];
        // engine #3824: a row-strided F32 source (a column slice, e.g. qwen4exp's hc_inject) is read by
        // common.get_rows_strided_f32; its claim is the matcher's own rule, and the registry tail below decides.
        // A GET_ROWS with no ids (out_ids of a prompt ubatch that emits no logits: f32[4,0] from a strided [4,n]) has a
        // zero-element output: it falls through to zero_output_elision_supported below like every other empty producer,
        // and the scheduler elides it (can_elide_zero_output_node). Declining it here kept it on the CPU for nothing.
        if (!ggml::hrx::get_rows_tensor_supported(facts) && !ggml::hrx::small_rows_get_rows_strided_tensor_supported(op) &&
            !zero_output_elision_supported(op)) {
#if GGML_HRX_HIP_TENSOR_CLAIM
            // engine#679: no fork form reads a strided source (the QSA indexer cache's f16 row views), so an add-on
            // gather that does is asked by its own predicate (hip/hip-capabilities.h) instead of being refused here
            return ggml::hrx::hip_tensor_claimed(op);
#else
            return false;
#endif
        }
    }
    // Qwen3.8-Flash-Next routed experts have no correct/compilable HRX MUL_MAT_ID
    // kernel (IQ4_NL/IQ2_S weight types, or a 640-wide contraction that violates the
    // kernel's 256-multiple input_size constraint), so keep the expert GEMM on CPU.
    if (op->op == GGML_OP_MUL_MAT_ID && ggml::hrx::mul_mat_id_requires_cpu(op)) {
        return false;
    }
    // TOP_K is declared by hip/dispatch-hip-top-k.cpp (hip_declare_eager_op); claim only the shapes it executes,
    // so anything else keeps its CPU fallback instead of becoming an unsupported HRX node (engine #679).
    //
    // engine#2704: the shape test alone was the whole answer, and it says nothing about whether the registration
    // exists. `register_hip_top_k_dispatch` returns BEFORE `hip_declare_eager_op` when the hip_top_k_f32 code object is
    // not embedded, so on such a build this line claimed every well-shaped TOP_K while no matcher could execute it --
    // the engine#2639 class (claimed, then "unsupported HRX node", graph_compute -1). Measured on exactly that build
    // (kernel source absent, so the embedded table has no object): shape predicate yes, dispatch registry no,
    // hip_eager_op_declared(TOP_K) no. `eager_capability_declared` is the flag that call sets, so asking it here makes
    // the claim follow the registration without the one-node graph build and registry match that the generic tail
    // below would charge to every router layer.
    if (op->op == GGML_OP_TOP_K) {
        return eager_capability_declared(GGML_OP_TOP_K) && ggml::hrx::hip_top_k_tensor_supported(op);
    }
    // ARGSORT ids are produced only by common/dispatch-small-rows.cpp (common.argsort_rows_f32): claim only the shapes
    // that matcher executes, so a declined shape - or that registration switched off with GGML_HRX_DISABLE_DISPATCH -
    // keeps its CPU fallback instead of becoming an unsupported HRX node (engine #1259).
    if (op->op == GGML_OP_ARGSORT) {
        return ggml::hrx::small_rows_argsort_tensor_supported(op);
    }
    // A model weight in a host buffer has to be materialized into device memory before this backend can bind it, and
    // that residency is bounded (HostWeightCache::limit). A weight that cannot fit is declined here so the CPU serves
    // it, instead of failing the graph or staging a model-sized tensor per execution (engine #669).
    if (ggml::hrx::host_weight_exceeds_residency(op)) {
        return false;
    }
    if (zero_output_elision_supported(op)) {
        return true;
    }
    if (op->op == GGML_OP_DUP) {
        const ggml_tensor * source = op->src[0];
        if (source == nullptr) {
            return false;
        }
        const bool source_f32 = source->type == GGML_TYPE_F32;
        const bool output_f32 = op->type == GGML_TYPE_F32;
        const bool source_contiguous = ggml_is_contiguous(source);
        const bool output_contiguous = ggml_is_contiguous(op);
        const bool same_shape = ggml_are_same_shape(source, op);
        const bool separate_output = op->view_src == nullptr;
        const int64_t elements = ggml_nelements(op);
        const bool nonempty = elements > 0;
        const bool bounded = elements <= (int64_t{ 1 } << 30);
        return source_f32 && output_f32 && source_contiguous && output_contiguous && same_shape &&
               separate_output && nonempty && bounded;
    }
    const bool supported_binary = supported_binary_f32_tensor(op);
    if (supported_binary) {
        return true;
    }
    if (supported_scale_f32_tensor(op)) {
        return true;
    }
    if (supported_repeat_scalar_3d_f32_tensor(op)) {
        return true;
    }
    // Admit pooling for the amax-scale fusion; graph claim validates the complete chain.
    if (supported_full_max_pool_1d_f32_tensor(op)) {
        return true;
    }
    if (supported_qwen_attention_projection_get_rows_tensor(op)) {
        return true;
    }
    if (supported_qwen_attention_residual_add_tensor(op)) {
        return true;
    }
    if (supported_qwen_routed_ffn_reduce_add_tensor(op)) {
        return true;
    }
    const bool supported_unary = supported_unary_f32_tensor(op);
    if (supported_unary) {
        return true;
    }
    if (op->op == GGML_OP_NONE) {
        return true;
    }
    // a node already placed in HRX device memory (for example a KV cache view) cannot move to another backend
    const ggml_tensor * placed = op->view_src != nullptr ? op->view_src : op;
    if (placed->buffer != nullptr && ggml_backend_buffer_get_type(placed->buffer) == &device_context(device)->buft) {
        return eager_capability_declared(op->op);
    }
    // otherwise claim only nodes the dispatcher can execute, so the rest falls back to another backend instead of failing the graph
    // a node that only a fused dispatch executes keeps the per-op claim inside a model graph (fused-context-claim.h)
    // a view of a quantized KV cache is a pure alias: the scheduler resolves it to its storage and the
    // consuming FLASH_ATTN_EXT matcher decides whether it can run. test-backend-ops asks about the lone
    // VIEW node, which no matcher claims, so without this the q8_0 KV attention cases were reported
    // unsupported and silently skipped (29 of them).
    if (op->op == GGML_OP_VIEW && op->view_src != nullptr && op->type == GGML_TYPE_Q8_0) {
        return true;
    }
    // a node only a fused HIP dispatch executes, claimed by that matcher's own predicate (hip/hip-capabilities.h)
#if GGML_HRX_HIP_TENSOR_CLAIM
    if (ggml::hrx::hip_tensor_claimed(op)) {
        return true;
    }
#endif
    return eager_capability_declared(op->op) &&
           (ggml::hrx::fused_context_claim(
                op, [device](const ggml_tensor * tensor) { return device_supports_op(device, tensor); }) ||
            ggml::hrx::can_execute_standalone_op_as_graph(op, device_context(device)->architecture));
}

static ggml_backend_buffer_t device_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size,
                                                         size_t max_tensor_size) {
    GGML_UNUSED(max_tensor_size);
    // engine #2393: an IMPORT is not a mapping. This is the branch the buffer suite exercises and the one that needs an
    // imported handle; model_buffer_from_mmap stays as it was for mmap-backed weights.
    return hrx_imported_buffer_from_ptr(device_context(device), ptr, size);
}

static bool device_supports_buffer_type(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    auto * context = device_context(device);
    if (buft == &context->buft || buft == &context->host_buft || buft == &context->mapped_buft ||
        // engine #2393: an imported handle is HRX's own buffer type -- without this the scheduler refuses
        // every imported tensor, and device_buffer_from_host_ptr is how mmap-backed weights arrive.
        buft == &context->imported_buft) {
        return true;
    }
    // Claiming another backend's host buffer makes the scheduler place host-resident weights and every
    // node that follows them on HRX, so a CPU-only graph (-ngl 0) runs on the device over host tensors
    // (engine #1078). The in-place host path is opt-in now: GGML_HRX_CLAIM_HOST_BUFTS=1 asks for it.
    return environment_flag_enabled("GGML_HRX_CLAIM_HOST_BUFTS") && ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i device_i = {
    device_name,
    device_description,
    device_memory,
    device_type,
    device_props,
    device_init,
    device_buffer_type,
    device_host_buffer_type,
    device_buffer_from_host_ptr,
    device_supports_op,
    device_supports_buffer_type,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

static const char * registry_name(ggml_backend_reg_t registry) {
    GGML_UNUSED(registry);
    return "HRX";
}

static size_t registry_device_count(ggml_backend_reg_t registry) {
    return static_cast<ggml_backend_hrx_reg_context *>(registry->context)->devices.size();
}

static ggml_backend_dev_t registry_device(ggml_backend_reg_t registry, size_t index) {
    auto * context = static_cast<ggml_backend_hrx_reg_context *>(registry->context);
    GGML_ASSERT(index < context->devices.size());
    return &context->devices[index];
}

// [1bit] zero-copy sharing: proc "ggml_backend_buffer_export_dmabuf" (ggml-hrx-dmabuf.cpp)
static bool ggml_backend_hrx_buffer_export_dmabuf(ggml_backend_buffer_t buffer, int * fd, size_t * offset) {
    if (buffer == nullptr || buffer->iface.get_base != ggml_backend_hrx_buffer_base) {
        return false;
    }
    auto * context = buffer_context(buffer);
    // hrx_buffer_get_device_ptr is gone: the address is no longer a property of the buffer but of a (buffer, scope,
    // interface) triple, because the SDK now models per-scope memory domains. The old call exported the whole buffer as
    // IREE_HAL_EXTERNAL_STORAGE_TYPE_DEVICE_ADDRESS; the equivalent is DEVICE_ADDRESS at the QUEUE-site scope of the
    // family the device's queue belongs to. A buffer whose contract does not admit DEVICE_ADDRESS at that scope now
    // answers PERMISSION_DENIED here instead of returning a pointer -- that is the one case where this mapping can
    // refuse where the old one answered, and it is the honest answer for a memory model that asks what it is for.
    hrx_memory_scope_t scope = {};
    if (!HRX_CHECK(hrx_device_query_queue_family_memory_scope(context->device->device,
                                                              context->device->queue_family_ordinal,
                                                              HRX_MEMORY_SITE_QUEUE, &scope))) {
        return false;
    }
    uint64_t address = 0;
    if (!HRX_CHECK(hrx_buffer_query_address(context->buffer, scope, HRX_BUFFER_INTERFACE_DEVICE_ADDRESS, &address))) {
        return false;
    }
    return ggml::hrx::export_dmabuf(reinterpret_cast<void *>(static_cast<uintptr_t>(address)), buffer->size, fd, offset);
}

// engine #2500: the loader's file mapping is a MAPPED weight (host memory the runtime packs once, model_buffer_from_mmap),
// not an import. Since #371, device_buffer_from_host_ptr is the import path, and it is the generic entry the loader used,
// so every mmap-backed weight became a non-host imported buffer: a weight view an HRX matcher declines (ZAYA's grouped
// CCA conv) then had no backend at all ("pre-allocated tensor ... in a buffer that cannot run the operation").
// The loader asks for this by name for HRX devices (src/llama-model.cpp); other callers keep the import semantics.
static ggml_backend_buffer_t ggml_backend_hrx_model_buffer_from_mmap(ggml_backend_dev_t device, void * ptr, size_t size,
                                                                     size_t max_tensor_size) {
    GGML_UNUSED(max_tensor_size);
    return ggml::hrx::model_buffer_from_mmap(device_context(device), ptr, size);
}

static void * registry_proc(ggml_backend_reg_t registry, const char * name) {
    if (std::strcmp(name, "ggml_backend_buffer_export_dmabuf") == 0) {
        return (void *) ggml_backend_hrx_buffer_export_dmabuf;
    }
    if (std::strcmp(name, "ggml_backend_hrx_model_buffer_from_mmap") == 0) {
        return (void *) ggml_backend_hrx_model_buffer_from_mmap;
    }
    GGML_UNUSED(registry);
    GGML_UNUSED(name);
    return nullptr;
}

static const ggml_backend_reg_i registry_i = { registry_name, registry_device_count, registry_device, registry_proc };

static std::unique_ptr<ggml_backend_hrx_reg_context> create_registry_context() {
    auto         context = std::make_unique<ggml_backend_hrx_reg_context>();
    // engine#3590: no GPU device was asked for, so do not open /dev/kfd. HRX stays registered with zero devices.
    if (environment_flag_enabled("GGML_HRX_DISABLE")) {
        GGML_LOG_INFO("ggml_hrx: GGML_HRX_DISABLE is set (no GPU device requested): the HRX runtime is not "
                      "initialised and /dev/kfd is not opened (engine#3590)\n");
        return context;
    }
    // Owned groups (hrx-system 5fbb30ba84): the runtime, its device group and the queues/streams under them replace the
    // process-wide hrx_gpu_initialize/shutdown/device_count/device_get. Two things follow that a reader should see:
    //   * the event sink is no longer a global installed before init -- it is copied into the runtime at creation, so
    //     the GGML_HRX_LOG_DEVICE_EVENTS sink is installed here and nowhere else;
    //   * a device is created by URI from the discovery inventory, and the group owns it. The registry retains what it
    //     hands out and releases it in ~ggml_backend_hrx_reg_context, group before runtime.
    hrx_runtime_options_t options = {};
    options.event_sink            = hrx_device_event_sink_discard();
    if (environment_flag_enabled("GGML_HRX_LOG_DEVICE_EVENTS")) {
        options.event_sink.fn        = log_hrx_device_event;
        options.event_sink.user_data = nullptr;
    }
    hrx_runtime_t runtime = nullptr;
    hrx_status_t  status  = hrx_runtime_create(&options, hrx_host_allocator_system(), &runtime);
    if (!hrx_status_is_ok(status)) {
        // NOT silent (engine #1766): a failed init registers zero devices, and then every downstream symptom points at
        // something else -- `llama-bench --list-devices` prints "(none)", and `--device HRX0` is rejected as "invalid
        // device: HRX0", a complaint about the CLI argument rather than about a runtime that never initialised. The
        // status goes through hrx_check() so the line reads like every other HRX failure in this file (same
        // file:line:expression prefix, same status consumption); the first attempt found the cause to be a ROCr whose
        // libhsa-runtime64 does not export hsa_amd_queue_create, which that message names by symbol.
        hrx_check(status, "hrx_runtime_create", __FILE__, __LINE__);
        GGML_LOG_ERROR("ggml_hrx: the HRX runtime did not initialise, so this backend registers no devices: "
                       "--list-devices will print none and --device HRX0 will be rejected as an invalid device. "
                       "The line above is the reason (engine #1766)\n");
        return context;
    }
    context->runtime     = runtime;
    context->initialized = true;
    // Discovery replaces hrx_gpu_device_count/hrx_gpu_device_get: the inventory is a list of HAL URIs and the group
    // creates exactly the devices asked for. One entry per endpoint on the new AMD driver -- the old driver's
    // empty-path pseudo-device (all visible GPUs as one logical device) is no longer in the inventory, and an entry
    // whose path is empty ("amdgpu://") is still skipped, which is the same filter the old loop applied.
    size_t              info_count = 0;
    hrx_device_info_t * infos      = nullptr;
    if (!HRX_CHECK(hrx_runtime_query_available_devices(runtime, "amdgpu", hrx_host_allocator_system(), &info_count,
                                                       &infos))) {
        return context;
    }
    std::vector<hrx_device_create_params_t> device_params;
    device_params.reserve(info_count);
    for (size_t i = 0; i < info_count; ++i) {
        const size_t uri_length = infos[i].uri != nullptr ? std::strlen(infos[i].uri) : 0;
        if (uri_length == 0 || infos[i].uri[uri_length - 1] == '/') {
            continue;
        }
        device_params.push_back({ infos[i].uri, HRX_WAIT_FLAG_NONE });
    }
    hrx_device_group_t group = nullptr;
    if (device_params.empty()) {
        GGML_LOG_WARN("ggml_hrx: the HRX inventory has no AMD GPU endpoint; the backend registers no devices\n");
    } else if (HRX_CHECK(hrx_device_group_create(runtime, device_params.size(), device_params.data(), &group))) {
        context->group = group;
    }
    // The inventory's URIs are borrowed by the group call only; the group has copied what it needs by now.
    hrx_host_allocator_free(hrx_host_allocator_system(), infos);
    const size_t count = group != nullptr ? hrx_device_group_device_count(group) : 0;
    context->device_contexts.reserve(count);
    context->devices.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        // Borrowed from the group; the registry retains its own reference so the device outlives a group release.
        hrx_device_t hrx_device = hrx_device_group_get_device(group, i);
        if (hrx_device == nullptr) {
            continue;
        }
        hrx_device_retain(hrx_device);
        auto device_ctx                      = std::make_unique<ggml_backend_hrx_device_context>();
        device_ctx->device                   = hrx_device;
        device_ctx->name                     = "HRX" + std::to_string(i);
        device_ctx->use_direct_host_bindings = environment_flag_enabled("GGML_HRX_USE_UNIFIED_MEMORY");
        if (device_ctx->use_direct_host_bindings) {
            GGML_LOG_INFO("ggml_hrx: direct coherent host bindings enabled by GGML_HRX_USE_UNIFIED_MEMORY\n");
        }
        // The queue the streams are created on. Family 0 is the device's compute family (dispatch + transfer + host
        // call + atomic roles), and ordinal 0 of it is the provisioned queue libhrx's device->dispatch_queue used to
        // be -- so the stream below lands on the same native queue it did before the re-architecture. A device that
        // provisions no queue in family 0 still supports acquisition; take one, and it is released the same way.
        hrx_queue_t queue = hrx_device_get_queue(hrx_device, 0, 0);
        if (queue != nullptr) {
            hrx_queue_retain(queue);
        } else if (!HRX_CHECK(hrx_queue_acquire(hrx_device, 0, nullptr, &queue))) {
            hrx_device_release(hrx_device);
            continue;
        }
        device_ctx->queue                = queue;
        device_ctx->queue_family_ordinal = 0;
        const std::optional<std::string> name =
            device_string_property(hrx_device, HRX_DEVICE_PROPERTY_NAME, "query HRX device name");
        const std::optional<std::string> architecture =
            device_string_property(hrx_device, HRX_DEVICE_PROPERTY_ARCHITECTURE, "query HRX device architecture");
        if (!name || !architecture) {
            release_device_resources(device_ctx.get());
            continue;
        }
        uint64_t memory = 0;
        if (!HRX_CHECK(
                hrx_device_get_property(hrx_device, HRX_DEVICE_PROPERTY_TOTAL_MEMORY, &memory, sizeof(memory)))) {
            release_device_resources(device_ctx.get());
            continue;
        }
        if (!HRX_CHECK(hrx_stream_create(device_ctx->queue, 0, &device_ctx->buffer_stream))) {
            release_device_resources(device_ctx.get());
            continue;
        }
        device_ctx->memory_total      = static_cast<size_t>(memory);
        size_t device_free            = device_ctx->memory_total;
        size_t device_total           = device_ctx->memory_total;
        device_free_total(device_ctx.get(), device_free, device_total);
        // A failed /proc read is "unknown", not "zero bytes left": kHostUnknown disables the term, while a measured zero must
        // refuse - a host with nothing left is the worst moment to admit a launch (engine #1502).
        size_t       host_raw       = 0;
        const size_t host_available =
            ggml::hrx::onebit::pool_host_term_read(ggml::hrx::host_memory_available_bytes, host_raw);
        const ggml::hrx::onebit::pool_budget_terms_t terms =
            ggml::hrx::onebit::pool_budget_terms(device_ctx->memory_total, device_free, host_available);
        device_ctx->memory_budget = terms.budget;
        if (device_ctx->memory_budget == 0 && device_ctx->memory_total != 0) {
            // Nothing fits under the ceiling: refuse the device here, loudly, instead of planning a launch that can
            // reach the fault line (#680). Report only, do not try to be clever about it.
            // engine #2069: the line names the term that made the budget zero -- a host-bound refusal that says "free GTT"
            // sends the operator to the wrong resource. The wording is a pure function so both branches are tested.
            GGML_LOG_ERROR("%s\n", ggml::hrx::onebit::pool_refusal_note(terms, device_total, device_free,
                                                                       device_ctx->name.c_str()).c_str());
            release_device_resources(device_ctx.get());
            continue;
        }
        if (device_ctx->memory_budget != 0) {
            const size_t reserve = ggml::hrx::onebit::pool_reserve_bytes(device_total);
            GGML_LOG_WARN("ggml_hrx: %s guardrail: GTT total %.1f GiB, in use %.1f GiB, ceiling %.1f GiB "
                          "(reserve %.1f GiB), pool budget %.1f GiB (GTT term %.1f GiB, host MemAvailable %.1f GiB) - a launch that needs more is refused here "
                          "rather than faulting the device (engine #680; bound by %s)\n",
                          device_ctx->name.c_str(), device_total / (1024.0 * 1024.0 * 1024.0),
                          (device_total > device_free ? device_total - device_free : 0) / (1024.0 * 1024.0 * 1024.0),
                          (device_total > reserve ? device_total - reserve : 0) / (1024.0 * 1024.0 * 1024.0),
                          reserve / (1024.0 * 1024.0 * 1024.0),
                          terms.budget / (1024.0 * 1024.0 * 1024.0),
                          terms.gtt_term / (1024.0 * 1024.0 * 1024.0),
                          host_raw == 0 ? -1.0 : terms.host_available / (1024.0 * 1024.0 * 1024.0),
                          terms.host_bound ? "the host" : (host_raw == 0 ? "the GTT counter (host unreadable)" : "the GTT counter"));
        }
        device_ctx->description       = *name + " (" + *architecture + ")";
        device_ctx->architecture      = *architecture;
        device_ctx->buft_context      = { device_ctx.get(), device_ctx->name, false };
        device_ctx->buft              = { buffer_type_i, nullptr, &device_ctx->buft_context };
        device_ctx->host_buft_context = { device_ctx.get(), device_ctx->name + "_HOST", true };
        device_ctx->host_buft         = { buffer_type_i, nullptr, &device_ctx->host_buft_context };
        ggml::hrx::model_buffer_from_mmap_init_type(device_ctx.get());
        context->device_contexts.emplace_back(std::move(device_ctx));
        context->devices.push_back({ device_i, nullptr, context->device_contexts.back().get() });
        context->device_contexts.back()->buft.device      = &context->devices.back();
        context->device_contexts.back()->host_buft.device = &context->devices.back();
        context->device_contexts.back()->mapped_buft.device = &context->devices.back();
    }
    return context;
}

}  // namespace

ggml_backend_reg_t ggml_backend_hrx_reg() {
    static std::unique_ptr<ggml_backend_hrx_reg_context> context = create_registry_context();
    static ggml_backend_reg registry = { GGML_BACKEND_API_VERSION, registry_i, context.get() };
    for (auto & device : context->devices) {
        device.reg = &registry;
    }
    return &registry;
}

ggml_backend_t ggml_backend_hrx_init(size_t device) {
    ggml_backend_reg_t registry = ggml_backend_hrx_reg();
    if (device >= ggml_backend_reg_dev_count(registry)) {
        return nullptr;
    }
    return ggml_backend_dev_init(ggml_backend_reg_dev_get(registry, device), nullptr);
}

bool ggml_backend_is_hrx(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_hrx_guid());
}

bool ggml_backend_hrx_get_cache_stats(ggml_backend_t backend, ggml_backend_hrx_cache_stats * stats) {
    if (!ggml_backend_is_hrx(backend) || stats == nullptr) {
        return false;
    }
    auto * context = static_cast<ggml_backend_hrx_context *>(backend->context);
    const ggml::hrx::GraphProgramCacheStats graph_stats = context->graph_programs.stats();
    const ggml::hrx::PreparedCommandProgramCacheStats prepared_stats = context->prepared_programs.stats();
    const ggml::hrx::HostWeightCacheStats weight_stats = context->host_weights.stats();
    stats->graph_program_builds                                      = graph_stats.builds;
    stats->graph_program_hits                                        = graph_stats.hits;
    stats->prepared_program_builds = prepared_stats.builds;
    stats->prepared_program_hits   = prepared_stats.hits;
    stats->weight_materializations = weight_stats.misses;
    stats->weight_reuses = weight_stats.hits;
    stats->weight_uploaded_bytes = weight_stats.materialized_bytes;
    stats->weight_live_allocations = weight_stats.allocation_count;
    stats->weight_live_bytes = weight_stats.resident_bytes;
    stats->weight_duplicate_warnings = weight_stats.duplicate_warnings;
    return true;
}

int ggml_backend_hrx_get_device_count() {
    return static_cast<int>(ggml_backend_reg_dev_count(ggml_backend_hrx_reg()));
}

ggml_backend_buffer_type_t ggml_backend_hrx_buffer_type(size_t device) {
    ggml_backend_reg_t registry = ggml_backend_hrx_reg();
    return device < ggml_backend_reg_dev_count(registry) ?
               ggml_backend_dev_buffer_type(ggml_backend_reg_dev_get(registry, device)) :
               nullptr;
}

ggml_backend_buffer_t hrx_mapped_buffer_from_ptr(ggml_backend_hrx_device_context * device, void * ptr, size_t size) {
    // engine #2393: a mapped weight is host memory the loader owns, presented as a window -- the same shape as an
    // import with two fields different: buft is mapped_buft (host-visible on purpose, the scheduler's placement for a
    // mapped weight depends on it) and there is no parent allocation to inherit from. imported = true is the honest
    // ownership flag: nothing here was allocated by the backend, so buffer_free must neither release a handle (there
    // is none) nor credit the pool.
    if (ptr == nullptr || size == 0 || reinterpret_cast<uintptr_t>(ptr) % TENSOR_ALIGNMENT != 0) {
        GGML_LOG_ERROR("%s: refusing host pointer %p (size %zu): it must be non-null and %d-byte aligned\n", __func__,
                       ptr, size, TENSOR_ALIGNMENT);
        return nullptr;
    }
    const uint64_t generation = g_allocation_generation.fetch_add(1);
    auto * context = new (std::nothrow) ggml_backend_hrx_buffer_context{
        device, nullptr, static_cast<uint8_t *>(ptr), generation, generation, false, true, 0, 0, nullptr,
    };
    if (context == nullptr) {
        return nullptr;
    }
    return ggml_backend_buffer_init(&device->mapped_buft, buffer_i, context, size);
}

ggml_backend_buffer_t hrx_imported_buffer_from_ptr(ggml_backend_hrx_device_context * device, void * ptr, size_t size) {
    // engine #2393: a zero-copy import is an HRX buffer whose storage is the caller's, not a retagged CPU buffer --
    // retagging made ggml_backend_hrx_buffer_context_from_buffer() read a CPU context as an HRX one, so
    // context->imported and context->buffer were unrelated memory. Nothing is allocated, so nothing is released:
    // buffer_free skips the arena release for a null context->buffer and now skips the pool credit too.
    // engine #2393: an imported subregion is a VIEW of an allocation that may already exist, so it inherits that
    // allocation's direct-bindability and identity rather than reading the device's current mode -- the caller
    // allocates a coherent buffer, restores the flag, and only then imports a subregion of it, and the subregion
    // stays direct-bindable because that property belongs to the allocation. A bare host pointer with no parent
    // registered is the caller's own memory: no identity to inherit, and the device flag is the only signal.
    const ggml::hrx::HostBufferRef parent = device->host_buffers.find(ptr, size);
    const uint64_t               fresh    = g_allocation_generation.fetch_add(1);
    const uint64_t               identity   = parent.valid() ? parent.identity() : fresh;
    const uint64_t               generation = parent.valid() ? parent.generation() : fresh;
    const bool                   direct     = parent.valid() ? parent.direct_bindable() : device->use_direct_host_bindings;
    // engine #2393: the import borrows the parent's handle -- it IS a window on that allocation, and the case
    // asserts imported_context->buffer == the parent's. buffer_free must therefore not release it (see below).
    // engine #2393: the import's physical offset is its byte offset INSIDE the parent allocation (the case asserts
    // 256 for a subregion taken at base + 256), and its physical capacity is the parent's -- the window sees the
    // whole allocation at that offset, which is what a direct binding needs.
    const size_t physical_offset = parent.valid()
        ? static_cast<size_t>(static_cast<uint8_t *>(ptr) - static_cast<uint8_t *>(parent.base()))
        : 0;
    const size_t physical_capacity = parent.valid() ? parent.capacity() : 0;
    // engine #2393: retained_base marks the buffer as part of a SHARED host region, which is what makes the binding
    // resolver add physical_offset to the tensor offset (backend-buffer-binding.cpp:92-93). buffer_alloc sets it to
    // the allocation base for a host-visible buffer, so a window into that allocation inherits it.
    uint8_t * retained_base = parent.valid() ? static_cast<uint8_t *>(parent.base()) : nullptr;
    auto * context = new (std::nothrow) ggml_backend_hrx_buffer_context{
        device, parent.valid() ? parent.buffer() : nullptr, static_cast<uint8_t *>(ptr), identity, generation, direct,
        true, physical_offset, physical_capacity, retained_base,
    };
    if (context == nullptr) {
        return nullptr;
    }
    // engine #2393: a dedicated non-host buffer type -- mapped_buft is host-visible on purpose (model weights), and
    // an import is a direct binding, not a host allocation. The coherent-subregion case asserts both halves together.
    return ggml_backend_buffer_init(&device->imported_buft, buffer_i, context, size);
}

GGML_BACKEND_DL_IMPL(ggml_backend_hrx_reg)

#include "command-program-executor.h"

#include "dispatch/command-program-diagnostics.h"
#include "dispatch/command-program-resolver.h"
#include "ggml-impl.h"
#include "hrx-interop-utils.h"
#include "runtime/graph-record-order.h"
#include "runtime/host-gap-profile.h"
#include "runtime/host-weight-working-set.h"
#include "runtime/hrx-sleeping-wait.h"
#include "runtime/kernel-executable-cache.h"
#include "runtime/transient-arena.h"
#include "hrx-1bit-safety.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace ggml::hrx {

GraphReplayStreamState::~GraphReplayStreamState() {
    clear();
}

void GraphReplayStreamState::clear() {
    for (PendingHostWriteback & writeback : pending_host_writebacks_) {
        if (writeback.retained_buffer != nullptr) {
            hrx_buffer_release(writeback.retained_buffer);
            writeback.retained_buffer = nullptr;
        }
    }
    pending_host_writebacks_.clear();
}

void GraphReplayStreamState::mark_stream_synchronized() {
    for (PendingHostWriteback & writeback : pending_host_writebacks_) {
        if (writeback.host_destination != nullptr && writeback.mapped_source != nullptr && writeback.size > 0) {
            std::memcpy(writeback.host_destination, writeback.mapped_source, writeback.size);
        }
        if (writeback.retained_buffer != nullptr) {
            hrx_buffer_release(writeback.retained_buffer);
            writeback.retained_buffer = nullptr;
        }
    }
    pending_host_writebacks_.clear();
}

void GraphReplayStreamState::add_host_writeback(void *       host_destination,
                                                const void * mapped_source,
                                                size_t       size,
                                                hrx_buffer_t buffer) {
    if (buffer != nullptr) {
        hrx_buffer_retain(buffer);
    }
    pending_host_writebacks_.push_back({ host_destination, mapped_source, size, buffer });
}

PreparedProgramConstantBuffer::~PreparedProgramConstantBuffer() {
    if (buffer != nullptr) {
        hrx_buffer_release(buffer);
    }
}

size_t PreparedCommandProgram::retained_bytes() const {
    size_t bytes = 0;
    for (const HostStagingBuffer & staging : host_staging) {
        bytes += staging.length;
    }
    for (const PreparedProgramConstantBuffer & constant : program_constants) {
        bytes += constant.size;
    }
    return bytes;
}

PreparedProgramConstantBuffer::PreparedProgramConstantBuffer(PreparedProgramConstantBuffer && other) noexcept :
    value(other.value),
    name(std::move(other.name)),
    buffer(std::exchange(other.buffer, nullptr)),
    size(other.size) {
    other.size = 0;
}

PreparedProgramConstantBuffer & PreparedProgramConstantBuffer::operator=(
    PreparedProgramConstantBuffer && other) noexcept {
    if (this != &other) {
        if (buffer != nullptr) {
            hrx_buffer_release(buffer);
        }
        value        = other.value;
        name         = std::move(other.name);
        buffer       = std::exchange(other.buffer, nullptr);
        size         = other.size;
        other.size   = 0;
    }
    return *this;
}

RecordedCommandGraph::~RecordedCommandGraph() {
    if (exec != nullptr) {
        hrx_graph_exec_release(exec);
    }
    if (graph != nullptr) {
        hrx_graph_release(graph);
    }
    for (hrx_buffer_t buffer : retained_buffers) {
        hrx_buffer_release(buffer);
    }
    for (hrx_executable_t executable : retained_executables) {
        hrx_executable_release(executable);
    }
}

RecordedCommandGraph::RecordedCommandGraph(RecordedCommandGraph && other) noexcept :
    graph(std::exchange(other.graph, nullptr)),
    exec(std::exchange(other.exec, nullptr)),
    retained_buffers(std::move(other.retained_buffers)),
    retained_executables(std::move(other.retained_executables)),
    bound_transient_arena_allocation_id(other.bound_transient_arena_allocation_id),
    dispatch_count(other.dispatch_count),
    status(std::move(other.status)) {
    other.bound_transient_arena_allocation_id = kInvalidTransientArenaAllocationId;
    other.dispatch_count                      = 0;
}

RecordedCommandGraph & RecordedCommandGraph::operator=(RecordedCommandGraph && other) noexcept {
    if (this != &other) {
        if (exec != nullptr) {
            hrx_graph_exec_release(exec);
        }
        if (graph != nullptr) {
            hrx_graph_release(graph);
        }
        for (hrx_buffer_t buffer : retained_buffers) {
            hrx_buffer_release(buffer);
        }
        for (hrx_executable_t executable : retained_executables) {
            hrx_executable_release(executable);
        }
        graph                                = std::exchange(other.graph, nullptr);
        exec                                 = std::exchange(other.exec, nullptr);
        retained_buffers                          = std::move(other.retained_buffers);
        retained_executables                      = std::move(other.retained_executables);
        bound_transient_arena_allocation_id  = other.bound_transient_arena_allocation_id;
        dispatch_count                       = other.dispatch_count;
        status                               = std::move(other.status);
        other.bound_transient_arena_allocation_id = kInvalidTransientArenaAllocationId;
        other.dispatch_count                      = 0;
    }
    return *this;
}

namespace {

static const char * status_first_error(const Status & status) {
    return status.errors().empty() ? "" : status.errors().front().c_str();
}

static bool environment_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value != nullptr && value[0] != '\0' && !(value[0] == '0' && value[1] == '\0');
}

static size_t environment_size_value(const char * name, size_t fallback) {
    const char * value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return fallback;
    }
    return static_cast<size_t>(std::strtoull(value, nullptr, 0));
}

static void debug_serial_log(const char * event, const char * phase, const std::string & detail) {
    std::fprintf(stderr, "hrx debug serial: %s phase=%s", event, phase);
    if (!detail.empty()) {
        std::fprintf(stderr, " %s", detail.c_str());
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

class DebugSerialExecutionTrace {
  public:
    explicit DebugSerialExecutionTrace(const CommandProgramExecutionContext & context) :
        context_(context),
        enabled_(debug_serial_command_execution_enabled()) {}

    DebugSerialExecutionTrace(const CommandProgramExecutionContext & context, const CommandProgram & commands) :
        DebugSerialExecutionTrace(context) {
        if (enabled_) {
            std::ostringstream out;
            out << "main_commands=" << commands.commands.size()
                << " init_commands=" << commands.initialization_commands.size()
                << " transient_arena=" << commands.transients.arena_size;
            program_detail_ = out.str();
        }
    }

    DebugSerialExecutionTrace(const CommandProgramExecutionContext & context,
                              const PreparedCommandProgram &         commands) :
        DebugSerialExecutionTrace(context) {
        if (enabled_) {
            std::ostringstream out;
            out << "main_commands=" << commands.commands.size()
                << " init_commands=" << commands.initialization_commands.size();
            program_detail_ = out.str();
        }
    }

    bool enabled() const {
        return enabled_;
    }

    void log_program_begin() const {
        log("begin", "command-program", program_detail_);
    }

    void log_program_end(bool success) const {
        log(success ? "end" : "failed", "command-program", program_detail_);
    }

    bool sync_program_phase(const char * phase) const {
        return sync(phase, program_detail_);
    }

    bool sync(const char * phase, const std::string & detail = {}) const {
        if (!enabled_) {
            return true;
        }
        log("sync-begin", phase, detail);
        if (ErrorResult error = take_status(hrx_stream_synchronize(context_.stream))) {
            GGML_LOG_ERROR("HRX debug serial sync failed phase=%s %s: %s\n", phase, detail.c_str(), error->c_str());
            return false;
        }
        log("sync-end", phase, detail);
        return true;
    }

    bool should_trace_program(size_t command_count) const {
        const char * value = std::getenv("GGML_HRX_DEBUG_SERIAL_PROGRAM_COMMANDS");
        return value == nullptr || value[0] == '\0' || command_count == std::strtoull(value, nullptr, 0);
    }

    bool should_trace_command(size_t program_command_count, size_t index) const {
        if (!should_trace_program(program_command_count)) {
            return false;
        }
        const size_t start = environment_size_value("GGML_HRX_DEBUG_SERIAL_START_COMMAND", 0);
        const size_t end   = environment_size_value("GGML_HRX_DEBUG_SERIAL_END_COMMAND",
                                                    std::numeric_limits<size_t>::max());
        return index >= start && index <= end;
    }

    void log(const char * event, const char * phase, const std::string & detail = {}) const {
        if (enabled_) {
            debug_serial_log(event, phase, detail);
        }
    }

    static std::string command_detail(const char *           list_kind,
                                      size_t                 list_size,
                                      size_t                 index,
                                      const PreparedCommand & command) {
        std::ostringstream out;
        out << "list=" << list_kind
            << " index=" << index
            << " list_commands=" << list_size
            << " ordinal=" << command.ordinal
            << " kind=" << command_kind_name(command.kind);
        if (command.kind == CommandKind::Kernel) {
            out << " kernel_id=" << command.kernel.specialization.kernel_id
                << " bindings=" << command.kernel.bindings.size();
        }
        return out.str();
    }

    static std::string list_detail(const char * list_kind, size_t list_size, size_t program_command_count) {
        std::ostringstream out;
        out << "list=" << list_kind
            << " list_commands=" << list_size
            << " main_commands=" << program_command_count;
        return out.str();
    }

    static std::string host_staging_detail(const HostStagingBuffer & staging) {
        std::ostringstream out;
        out << "value=" << staging.value << " length=" << staging.length;
        return out.str();
    }

  private:
    const CommandProgramExecutionContext & context_;
    bool                                   enabled_ = false;
    std::string                            program_detail_;
};

#define HRX_DEBUG_SERIAL_SYNC(trace, phase) \
    do {                                    \
        if (!(trace).sync_program_phase(phase)) { \
            return false;                   \
        }                                   \
    } while (0)

static bool resource_access_writes(ResourceAccess access) {
    return access == ResourceAccess::Write || access == ResourceAccess::ReadWrite;
}

static Status command_program_metadata_context_valid(const CommandProgramExecutionContext & context) {
    Status status;
    if (context.target == nullptr) {
        status.log("missing HRX target");
        return status;
    }
    if (context.corpus == nullptr) {
        status.log("missing HRX kernel corpus");
        return status;
    }
    return status;
}

static Status command_program_preparation_context_valid(const CommandProgramExecutionContext & context) {
    Status status;
    if (context.device == nullptr) {
        status.log("missing HRX device");
        return status;
    }
    if (context.kernel_executables == nullptr) {
        status.log("missing HRX kernel executable cache");
        return status;
    }
    if (context.host_transfers == nullptr) {
        status.log("missing HRX host transfer manager");
        return status;
    }
    if (context.host_weights == nullptr) {
        status.log("missing HRX host weight cache");
        return status;
    }
    return status;
}

static Status command_program_transient_context_valid(const CommandProgramExecutionContext & context,
                                                      const CommandProgram &                 commands) {
    Status status;
    if (commands.transients.arena_size == 0) {
        return status;
    }
    if (context.transient_arena == nullptr) {
        status.log("missing HRX transient arena");
        return status;
    }
    if (context.stream == nullptr) {
        status.log("missing HRX stream for transient arena");
        return status;
    }
    return status;
}

static bool prepared_program_has_constant(const PreparedCommandProgram & prepared, ValueId value) {
    for (const PreparedProgramConstantBuffer & constant : prepared.program_constants) {
        if (constant.value == value) {
            return true;
        }
    }
    return false;
}

static bool prepared_execution_context_valid(const CommandProgramExecutionContext & context) {
    if (context.stream == nullptr) {
        GGML_LOG_ERROR("%s: missing HRX stream\n", __func__);
        return false;
    }
    return true;
}

static Status ensure_transient_arena(const CommandProgramExecutionContext & context,
                                     const CommandProgram &                 commands,
                                     TransientArenaAllocationRef &          allocation) {
    allocation    = {};
    Status status = command_program_transient_context_valid(context, commands);
    if (!status.success()) {
        return status;
    }
    if (commands.transients.arena_size == 0) {
        return status;
    }
    status = context.transient_arena->ensure_capacity(context.device, context.stream, commands.transients.arena_size,
                                                            context.pool_budget);
    if (!status.success()) {
        return status;
    }
    allocation = context.transient_arena->current_allocation();
    return status;
}

static Status initialize_command_program_constants(const CommandProgramExecutionContext & context,
                                                   const CommandProgram &                 commands,
                                                   const TransientArenaAllocationRef &    allocation,
                                                   const PreparedCommandProgram &         prepared) {
    Status status;
    if (commands.constant_initializations.empty()) {
        return status;
    }
    for (const ConstantInitialization & initialization : commands.constant_initializations) {
        if (prepared_program_has_constant(prepared, initialization.value)) {
            continue;
        }
        if (allocation.buffer == nullptr) {
            status.log("command program has constant initialization %s without a transient arena allocation",
                       initialization.name.c_str());
            continue;
        }
        const TransientAllocation * transient = find_transient_allocation(commands.transients, initialization.value);
        if (transient == nullptr) {
            status.log("constant initialization %s references missing transient value %d", initialization.name.c_str(),
                       initialization.value.value);
            continue;
        }
        if (initialization.offset > transient->size ||
            initialization.data.size() > transient->size - initialization.offset) {
            status.log("constant initialization %s is outside transient allocation length %zu",
                       initialization.name.c_str(), transient->size);
            continue;
        }
        // TODO: Track initialized transient arena allocation ids so constants are not transferred every invocation.
        if (context.host_transfers == nullptr) {
            status.log("constant initialization %s requires a host transfer manager", initialization.name.c_str());
            continue;
        }
        Status upload_status = context.host_transfers->upload_synchronous(
            context.stream, initialization.data.data(), allocation.buffer,
            transient->arena_offset + initialization.offset, initialization.data.size());
        if (!upload_status.success()) {
            status.log("failed to upload constant initialization %s", initialization.name.c_str());
            status.append(upload_status);
        }
    }
    return status;
}

static Status initialize_command_program_completion_counters(const CommandProgramExecutionContext & context,
                                                             const CommandProgram &                 commands,
                                                             const TransientArenaAllocationRef &    allocation) {
    Status status;
    if (commands.completion_counters.byte_count == 0) {
        return status;
    }
    if (allocation.buffer == nullptr) {
        status.log("command program has completion counters without a transient arena allocation");
        return status;
    }
    if (commands.completion_counters.arena_offset > commands.transients.arena_size ||
        commands.completion_counters.byte_count >
            commands.transients.arena_size - commands.completion_counters.arena_offset) {
        status.log("completion counter initialization is outside transient arena length %zu",
                   commands.transients.arena_size);
        return status;
    }
    const uint32_t zero_pattern = 0;
    if (ErrorResult error = take_status(
            hrx_stream_fill_buffer(context.stream, allocation.buffer, commands.completion_counters.arena_offset,
                                   commands.completion_counters.byte_count, &zero_pattern, sizeof(zero_pattern)))) {
        status.log("failed to initialize completion counters: %s", error->c_str());
    }
    return status;
}

static std::string format_resolved_command_context(const ResolvedCommand & command) {
    std::ostringstream out;
    out << "command " << command.ordinal << " kind=" << command_kind_name(command.kind)
        << " kernel_id=" << command.kernel.kernel_id << " bindings=" << command.bindings.size();
    return out.str();
}

static std::string format_prepared_command_context(const PreparedCommand & command) {
    std::ostringstream out;
    out << "command " << command.ordinal << " kind=" << command_kind_name(command.kind);
    if (command.kind == CommandKind::Kernel) {
        out << " kernel_id=" << command.kernel.specialization.kernel_id
            << " bindings=" << command.kernel.bindings.size();
    }
    return out.str();
}

static Dispatch build_dispatch(const ResolvedCommand & command) {
    Dispatch dispatch;
    dispatch.kernel = command.kernel;
    dispatch.bindings.reserve(command.bindings.size());
    for (const ResolvedCommandBinding & binding : command.bindings) {
        DispatchBinding dispatch_binding;
        dispatch_binding.value         = binding.binding.value;
        dispatch_binding.offset        = binding.binding.offset;
        dispatch_binding.length        = binding.binding.length;
        dispatch_binding.layout        = binding.binding.layout;
        dispatch_binding.source_type   = binding.binding.source_type;
        dispatch_binding.input_size    = binding.binding.input_size;
        dispatch_binding.output_size   = binding.binding.output_size;
        dispatch_binding.source_length = binding.binding.source_length;
        dispatch.bindings.push_back(std::move(dispatch_binding));
    }
    return dispatch;
}

struct GraphValueAccess {
    bool read  = false;
    bool write = false;
    // AMD: written by a main command, not only by an initializer. Initializers may synthesize device metadata from
    // caller inputs, but only main graph writes are observable on the host.
    bool main_write = false;
    bool        native_read         = false;
    bool        transformed_read    = false;
    bool        layout_conflict     = false;
    std::string layout              = kNativeWeightLayout;
    ggml_type   source_type         = GGML_TYPE_COUNT;
    int64_t     input_size          = 0;
    int64_t     output_size         = 0;
    size_t      source_length       = 0;
    size_t      materialized_length = 0;
    // GGML_HRX_HOST_WEIGHT_TRACE=2 only: the kernels of this program that read the value, with the layout each asks for
    // (engine #2137: a weight held in two layouts is two kernels disagreeing, and the copy line alone cannot say which).
    std::vector<std::pair<uint64_t, std::string>> readers;
};

static bool host_weight_copy_trace_enabled() {
    static const bool enabled = [] {
        const char * trace = std::getenv("GGML_HRX_HOST_WEIGHT_TRACE");
        return trace != nullptr && std::atoi(trace) >= 2;
    }();
    return enabled;
}

static std::unordered_map<int32_t, GraphValueAccess> collect_graph_value_access(const CommandProgram & commands) {
    std::unordered_map<int32_t, GraphValueAccess> access_by_value;
    auto append_command_list_access = [&](const std::vector<Command> & command_list, bool main_commands) {
        for (const Command & command : command_list) {
            for (const CommandBinding & binding : command.bindings) {
                if (binding.origin != CommandBindingOrigin::GraphValue) {
                    continue;
                }
                GraphValueAccess & access = access_by_value[binding.value.value];
                access.main_write |= main_commands && resource_access_writes(binding.access);
                if (host_weight_copy_trace_enabled() && binding.access != ResourceAccess::Write) {
                    const std::pair<uint64_t, std::string> reader(command.kernel.kernel_id, binding.layout);
                    if (std::find(access.readers.begin(), access.readers.end(), reader) == access.readers.end()) {
                        access.readers.push_back(reader);
                    }
                }
                switch (binding.access) {
                    case ResourceAccess::Read:
                        access.read = true;
                        break;
                    case ResourceAccess::Write:
                        access.write = true;
                        break;
                    case ResourceAccess::ReadWrite:
                        access.read  = true;
                        access.write = true;
                        break;
                }
                if (binding.access == ResourceAccess::Write) {
                    continue;
                }
                if (binding.layout == kNativeWeightLayout) {
                    access.native_read = true;
                    if (access.transformed_read) {
                        access.layout_conflict = true;
                    }
                    continue;
                }
                if (binding.offset != 0 || binding.source_length == 0 || binding.length == 0 ||
                    binding.source_type == GGML_TYPE_COUNT || binding.input_size <= 0 || binding.output_size <= 0) {
                    access.layout_conflict = true;
                    continue;
                }
                if (!access.transformed_read) {
                    access.transformed_read    = true;
                    access.layout              = binding.layout;
                    access.source_type         = binding.source_type;
                    access.input_size          = binding.input_size;
                    access.output_size         = binding.output_size;
                    access.source_length       = binding.source_length;
                    access.materialized_length = binding.length;
                } else if (access.layout != binding.layout || access.source_type != binding.source_type ||
                           access.input_size != binding.input_size || access.output_size != binding.output_size ||
                           access.source_length != binding.source_length ||
                           access.materialized_length != binding.length) {
                    access.layout_conflict = true;
                }
                if (access.native_read) {
                    access.layout_conflict = true;
                }
            }
        }
    };
    append_command_list_access(commands.initialization_commands, false);
    append_command_list_access(commands.commands, true);
    return access_by_value;
}

// Materialized bytes this binding is about to ask HostWeightCache::acquire() for, or 0 when it never gets there.
// Mirrors the request site in materialize_host_bindings() below (including the #914 skip and the #192 refusal), so the
// number the budget is judged on cannot drift from the number that is charged.
static size_t resident_request_bytes(const CommandProgramBinding & binding, const GraphValueAccess * access) {
    if (access == nullptr) {
        return 0;
    }
    const bool materialize_weight = binding.weight && access->read && !access->write &&
                                    (binding.requires_materialization() || access->transformed_read);
    if (!materialize_weight || access->layout_conflict || binding.length == 0) {
        return 0;
    }
    const size_t source_length = access->transformed_read ? access->source_length : binding.length;
    if (source_length > binding.length) {
        return 0;
    }
    return access->transformed_read ? access->materialized_length : binding.length;
}

// engine #669/#900: record what this program needs resident, before it asks for any of it. One entry per distinct
// weight, so the total is the model's host-weight set rather than the same weight counted once per program.
// engine #4088: the bytes this program is about to materialize, deduped the way the working set is (one entry per
// distinct weight, largest materialized length). The same weight can be bound by several commands of one program in
// different layouts, and summing those would refuse a plan that then charges less.
static size_t planned_host_weight_bytes(const CommandProgramBindings &                        bindings,
                                        const std::unordered_map<int32_t, GraphValueAccess> & access_by_value) {
    std::unordered_map<uint64_t, size_t> per_weight;
    for (const CommandProgramBinding & binding : bindings.bindings()) {
        const auto   found  = access_by_value.find(binding.value.value);
        const auto * access = found != access_by_value.end() ? &found->second : nullptr;
        const size_t bytes  = resident_request_bytes(binding, access);
        if (bytes == 0) {
            continue;
        }
        size_t & kept = per_weight[binding.identity];
        kept          = std::max(kept, bytes);
    }
    size_t total = 0;
    for (const auto & entry : per_weight) {
        total += entry.second;
    }
    return total;
}

static size_t observe_host_weight_working_set(const CommandProgramBindings &                        bindings,
                                              const std::unordered_map<int32_t, GraphValueAccess> & access_by_value) {
    size_t total = 0;
    for (const CommandProgramBinding & binding : bindings.bindings()) {
        const auto   found = access_by_value.find(binding.value.value);
        const auto * access = found != access_by_value.end() ? &found->second : nullptr;
        const size_t bytes  = resident_request_bytes(binding, access);
        host_weight_working_set_observe(binding.identity, binding.generation, bytes);
        total += bytes;
    }
    return total;
}

static bool same_weight_request(const CommandBinding & lhs, const CommandBinding & rhs) {
    const bool same_value = lhs.value == rhs.value;
    const bool same_layout = lhs.layout == rhs.layout;
    const bool native_layout = lhs.layout == kNativeWeightLayout;
    const bool same_transformation = native_layout ||
        (lhs.source_type == rhs.source_type && lhs.input_size == rhs.input_size &&
         lhs.output_size == rhs.output_size && lhs.source_length == rhs.source_length && lhs.length == rhs.length);
    return same_value && same_layout && same_transformation;
}

static CommandProgramWeightDemands collect_weight_demands(
    const CommandProgram & commands,
    const CommandProgramBindings & bindings,
    const std::unordered_map<int32_t, GraphValueAccess> & access_by_value) {
    CommandProgramWeightDemands result;
    std::unordered_map<int32_t, const CommandProgramBinding *> bindings_by_value;
    bindings_by_value.reserve(bindings.bindings().size());
    for (const CommandProgramBinding & binding : bindings.bindings()) {
        bindings_by_value.try_emplace(binding.value.value, &binding);
    }
    std::unordered_map<int32_t, std::vector<size_t>> demands_by_value;
    auto collect = [&](const std::vector<Command> & command_list) {
        for (const Command & command : command_list) {
            for (const CommandBinding & request : command.bindings) {
                const bool graph_value = request.origin == CommandBindingOrigin::GraphValue;
                const bool reads = request.access != ResourceAccess::Write;
                const bool eligible_access = graph_value && reads;
                if (!eligible_access) {
                    continue;
                }
                const auto found_access = access_by_value.find(request.value.value);
                const bool value_has_access = found_access != access_by_value.end();
                const bool value_is_written = value_has_access && found_access->second.write;
                if (value_is_written) {
                    continue;
                }
                const auto found_binding = bindings_by_value.find(request.value.value);
                const CommandProgramBinding * binding =
                    found_binding != bindings_by_value.end() ? found_binding->second : nullptr;
                const bool bound_weight = binding != nullptr && binding->weight;
                if (!bound_weight) {
                    continue;
                }
                const bool transformed = request.layout != kNativeWeightLayout;
                const bool retained_source = binding->source_host_data != nullptr;
                const bool missing_transformed_source = transformed && !retained_source;
                if (missing_transformed_source) {
                    result.status.log("weight value %d has no retained source for transformed layout %s",
                                      request.value.value, request.layout.c_str());
                    continue;
                }
                if (!retained_source) {
                    continue;
                }
                if (transformed) {
                    const bool has_type = request.source_type != GGML_TYPE_COUNT;
                    const bool has_input_size = request.input_size > 0;
                    const bool has_output_size = request.output_size > 0;
                    const bool valid_shape = has_type && has_input_size && has_output_size;
                    const bool starts_at_source = request.offset == 0;
                    const bool has_source_length = request.source_length != 0;
                    const bool source_fits = request.source_length <= binding->length;
                    const bool has_output_length = request.length != 0;
                    const bool valid_range = starts_at_source && has_source_length && source_fits && has_output_length;
                    const bool valid_transformation = valid_shape && valid_range;
                    if (!valid_transformation) {
                        result.status.log("weight value %d has invalid transformed layout request %s",
                                          request.value.value, request.layout.c_str());
                        continue;
                    }
                }

                // Validate every occurrence before deduplication, including malformed duplicates.
                auto & indices = demands_by_value[request.value.value];
                const auto found = std::find_if(indices.begin(), indices.end(), [&](size_t index) {
                    return same_weight_request(result.weights[index].request, request);
                });
                if (found != indices.end()) {
                    continue;
                }
                CommandProgramWeightDemand demand;
                demand.request = request;
                demand.requires_materialization = binding->requires_materialization() || transformed;
                demand.source.host_data = binding->source_host_data;
                demand.source.identity = binding->identity;
                demand.source.generation = binding->generation;
                demand.source.capacity = binding->capacity;
                demand.source.offset = binding->offset;
                demand.source.length = transformed ? request.source_length : binding->length;
                demand.source.materialized_length = transformed ? request.length : binding->length;
                demand.source.layout = request.layout;
                demand.source.source_type = transformed ? request.source_type : GGML_TYPE_COUNT;
                demand.source.input_size = request.input_size;
                demand.source.output_size = request.output_size;
                indices.push_back(result.weights.size());
                result.weights.push_back(std::move(demand));
            }
        }
    };
    collect(commands.initialization_commands);
    collect(commands.commands);
    return result;
}

static CommandProgramBindings materialize_host_bindings(const CommandProgramExecutionContext & context,
                                                        const CommandProgram &                 commands,
                                                        const CommandProgramBindings &         bindings,
                                                        PreparedCommandProgram &               prepared) {
    std::vector<CommandProgramBinding> materialized;
    Status                             status;
    materialized.reserve(bindings.bindings().size());
    const std::unordered_map<int32_t, GraphValueAccess> access_by_value = collect_graph_value_access(commands);
    // engine #669/#900: judge the budget against the set of host weights the model needs, not against one weight at a
    // time. The per-weight basis is not knowable before the carrier is chosen (acquire() charges the materialized
    // length: 132 B per row-block for the shared4 carrier against 136 B in the file for IQ4_XS, or 144 B for row64),
    // and the arena's advice (need + resident + parked) is a snapshot that moves with the budget - following it cycles,
    // measured 38 <-> 44 MiB on Qwen3-4B-IQ4_XS. Reported, not refused: a budget below the set means these weights run
    // on the CPU, which placement now decides with the same number.
    const size_t program_bytes = observe_host_weight_working_set(bindings, access_by_value);
    const size_t working_set   = host_weight_working_set_bytes();
    if (const char * trace = std::getenv("GGML_HRX_HOST_WEIGHT_TRACE")) {
        if (std::atoi(trace) != 0) {
            GGML_LOG_INFO("hrx host weight working set: %.1f MiB accumulated, %.1f MiB in this program\n",
                          working_set / (1024.0 * 1024.0), program_bytes / (1024.0 * 1024.0));
        }
    }
    const size_t residency_limit = HostWeightCache::residency_limit();
    if (residency_limit != 0 && working_set > residency_limit) {
        static bool working_set_reported = false;
        if (!working_set_reported) {
            working_set_reported = true;
            // GGML_LOG_ERROR, not GGML_LOG_WARN: the CLI's log sink drops WARN (the staging trace in this file notes
            // the same thing), and a budget message nobody can read is not a budget message. Advisory only.
            GGML_LOG_ERROR("hrx: the host weights this model needs come to %.1f MiB (%.1f MiB in this program), more "
                           "than GGML_HRX_HOST_WEIGHT_LIMIT_MB=%zu MiB, so they run on the CPU. That figure is a lower "
                           "bound: the arena also has to hold the slots parked while programs are in flight "
                           "(engine #900).\n",
                           working_set / (1024.0 * 1024.0), program_bytes / (1024.0 * 1024.0),
                           residency_limit / (1024 * 1024));
        }
    }
    // engine #4088: judge the program's weight set against the pool BEFORE the first copy. The per-allocation guard
    // refuses weight 51 of 140, 8.5 s into a load, with a line about that one weight -- and on a 101 GiB model against a
    // 90 GiB budget every one of those 140 refusals is the same fact: the set does not fit, so no retry can succeed. The
    // figures are the ones the charge will use (resident_request_bytes), plus what the ledger already holds. No staging
    // term: this program has not allocated any yet (it is taken inside the binding loop below), so reading it here would
    // always be zero -- review of #4088.
    if (context.pool_budget != 0) {
        ggml::hrx::onebit::pool_plan_t plan;
        // Growing the host-weight arena is charged to the pool as it happens, so `charged` already holds whatever of this
        // set is resident; netting resident bytes off is what keeps a warm binding set from being paid for twice. The
        // discount can only make the refusal rarer, never cause one, so a wrong estimate falls back to the guard below
        // rather than refusing a load that fits.
        const size_t resident = context.host_weights != nullptr ? context.host_weights->stats().resident_bytes : 0;
        plan.weights = ggml::hrx::onebit::pool_plan_net_weights(planned_host_weight_bytes(bindings, access_by_value), resident);
        plan.charged = ggml::hrx::onebit::pool_allocated();
        if (plan.weights != 0 && !ggml::hrx::onebit::pool_plan_fits(plan, context.pool_budget)) {
            // A failed program is visible to the caller; the alternative is materializing most of the set first and
            // leaving the arena half-filled for whatever runs next.
            status.log("%s", ggml::hrx::onebit::pool_plan_refusal_note(plan, context.pool_budget).c_str());
            return CommandProgramBindings::from_bindings({}, status);
        }
    }
    for (const CommandProgramBinding & binding : bindings.bindings()) {
        const auto             found_access = access_by_value.find(binding.value.value);
        const GraphValueAccess access =
            found_access != access_by_value.end() ? found_access->second : GraphValueAccess{};
        // A value that no command in this program references needs no device copy: staging it allocates a buffer that
        // is neither uploaded nor downloaded, one per shape (engine #914).
        if (found_access == access_by_value.end()) {
            materialized.push_back(binding);
            continue;
        }
        const bool materialize_weight = binding.weight && access.read && !access.write &&
                                        (binding.requires_materialization() || access.transformed_read);
        // The layout a command reads a value in is chosen by the dispatch builder from the tensor's type, before any
        // buffer exists; the repack into that layout happens only for a binding flagged as weights. So a quantised src0
        // in a buffer without GGML_BACKEND_BUFFER_USAGE_WEIGHTS is handed to a kernel that expects packed rows and
        // silently produces wrong numbers. The same graph, same weights, same leaves flips between garbage and exact
        // depending on that one flag (engine #969 measurement: usage ANY -> 1400/2560 nonfinite, usage WEIGHTS -> 9.7e-3,
        // byte-identical from a host or a device source). Refuse the program instead: a failed graph can be seen, a
        // wrong number cannot.
        // This also has to fire when the program asks for two layouts of the value (`layout_conflict`): the conflict
        // branch below is only reached for a *flagged* weight binding, so `ANY` + conflict used to fall through to the
        // raw binding and run anyway (same Q6_K tile, one gated q8_1 consumer + one get_rows of the SAME weight: the
        // get_rows consumer matches and the packed one returns 1400/2560 nonfinite, rc=0).
        if (!materialize_weight && access.transformed_read) {
            status.log("value %d is read in the packed weight layout '%s' but its buffer is not flagged as weights "
                       "(GGML_BACKEND_BUFFER_USAGE_WEIGHTS)%s; refusing to run that kernel over unpacked weight bytes",
                       binding.value.value, access.layout.c_str(),
                       access.layout_conflict ? " and the program also asks for a second, incompatible layout of it" : "");
            return CommandProgramBindings::from_bindings({}, status);
        }
        if (binding.length == 0 || (!binding.requires_materialization() && !materialize_weight)) {
            materialized.push_back(binding);
            continue;
        }
        if (materialize_weight) {
            if (access.layout_conflict) {
                status.log("weight value %d has conflicting resident layout requests", binding.value.value);
                materialized.push_back(binding);
                continue;
            }
            HostWeightSource source;
            source.host_data  = binding.host_data;
            source.device_buffer       = binding.host_data == nullptr ? binding.buffer : nullptr;
            source.identity   = binding.identity;
            source.generation = binding.generation;
            source.capacity   = binding.capacity;
            source.offset     = binding.offset;
            source.length              = access.transformed_read ? access.source_length : binding.length;
            source.materialized_length = resident_request_bytes(binding, &access);
            source.layout              = access.layout;
            source.source_type         = access.source_type;
            source.input_size          = access.input_size;
            source.output_size         = access.output_size;
            if (source.length > binding.length) {
                status.log("weight value %d layout source length %zu exceeds runtime length %zu", binding.value.value,
                           source.length, binding.length);
                materialized.push_back(binding);
                continue;
            }
            const unsigned long long misses_before = host_weight_copy_trace_enabled() ? context.host_weights->stats().misses : 0;
            HostWeightAcquireResult resident =
                context.host_weights->acquire(context.device, context.stream, *context.host_transfers, source, context.pool_budget);
            // One line per device copy made, after HostWeightCache's own "hrx weight copy:" line for it: which kernels of
            // this program read the weight, and in which layout. `layout=` is the copy just made.
            if (host_weight_copy_trace_enabled() && context.host_weights->stats().misses != misses_before) {
                std::string readers;
                for (const auto & reader : access.readers) {
                    const KernelDefinition * definition =
                        context.corpus != nullptr && context.target != nullptr ?
                            resolve_kernel_definition(*context.corpus, context.target, reader.first).definition :
                            nullptr;
                    readers += readers.empty() ? "" : ",";
                    readers += kernel_definition_name_or_id(definition, reader.first) + "@" + reader.second;
                }
                GGML_LOG_ERROR("hrx weight copy readers: id=%llu off=%zu layout=%s readers=%s\n",
                               (unsigned long long) source.identity, source.offset, source.layout.c_str(), readers.c_str());
            }
            if (!resident.valid()) {
                // engine #1618: this line and the HSA error behind it carried no pool figure,
                // so an 89 GB model materialized against a 66.6 GiB budget read as a
                // flash-attention bug. Name the size and the budget the upload competed for.
                size_t gtt_total = 0, gtt_used = 0;
                if (ggml::hrx::onebit::gtt_counters(gtt_total, gtt_used)) {
                    const bool  fixed    = ggml::hrx::onebit::pool_budget_is_fixed_limit();
                    const size_t gtt_free = gtt_total > gtt_used ? gtt_total - gtt_used : 0;
                    const size_t left     = ggml::hrx::onebit::pool_budget(gtt_total, gtt_free);
                    const double as_gib   = 1.0 / (1024.0 * 1024.0 * 1024.0);
                    // #1618 review: pool_budget() is the headroom LEFT NOW (ceiling - in use), not the figure the
                    // open-time guardrail line calls the pool budget, and under GGML_HRX_POOL_LIMIT_MB it is a fixed
                    // limit instead. Naming it correctly is the whole point of this line.
                    status.log("materialize host weight value %d failed: %zu bytes requested, "
                               "GTT %.2f of %.2f GiB in use, %s %.2f GiB%s",
                               binding.value.value, source.length,
                               (double)gtt_used * as_gib, (double)gtt_total * as_gib,
                               fixed ? "fixed limit" : "headroom now", (double)left * as_gib,
                               fixed ? " (GGML_HRX_POOL_LIMIT_MB)"
                                     : " (ceiling - in use; the open-time pool budget is the guardrail line)");
                } else {
                    status.log("materialize host weight value %d failed: %zu bytes requested",
                               binding.value.value, source.length);
                }
                status.append(resident.status);
                materialized.push_back(binding);
                continue;
            }
            CommandProgramBinding device_binding = binding;
            device_binding.buffer                = resident.lease.buffer();
            device_binding.host_data             = nullptr;
            device_binding.offset                = resident.lease.offset();
            device_binding.length                = resident.lease.length();
            device_binding.capacity              = resident.lease.length();
            // The merged bind step finds a transformed binding by (value, layout, transformation)
            // (CommandProgramBindings::find), so the resident binding has to say which layout it holds.
            if (access.transformed_read) {
                device_binding.layout             = access.layout;
                device_binding.layout_source_type = access.source_type;
                device_binding.input_size         = access.input_size;
                device_binding.output_size        = access.output_size;
                device_binding.source_length      = access.source_length;
            }
            materialized.push_back(device_binding);
            prepared.resident_host_weights.push_back({ binding.value, source, resident.lease });
            continue;
        }

        if (binding.host_data == nullptr) {
            materialized.push_back(binding);
            continue;
        }

        HostStagingBuffer staging;
        Status            allocation_status = allocate_host_staging_buffer(context.device, binding.length, staging,
                                                         context.pool_budget);
        if (!allocation_status.success()) {
            status.log("allocate host staging for value %d failed", binding.value.value);
            status.append(allocation_status);
            materialized.push_back(binding);
            continue;
        }
        staging.value                        = binding.value.value;
        staging.host_data                    = static_cast<uint8_t *>(binding.host_data) + binding.offset;
        staging.upload                       = access.read;
        // ours: never write a graph input back to the caller's host tensor (ggml reuses that memory). AMD: only main
        // graph writes are observable; initializers may synthesize device metadata from caller inputs.
        staging.download                     = access.main_write && !binding.graph_input;
        if (staging.upload && context.host_buffers != nullptr) {
            staging.source_host_buffer = context.host_buffers->find(staging.host_data, staging.length);
        }
        CommandProgramBinding device_binding = binding;
        device_binding.buffer                = staging.buffer;
        device_binding.host_data             = nullptr;
        device_binding.offset                = 0;
        device_binding.capacity              = binding.length;
        materialized.push_back(device_binding);
        prepared.host_staging.push_back(std::move(staging));
    }
    // engine #674: what the staging round trip actually carries. A graph whose weight ops all run on the CPU turns
    // every weight into a staging buffer, so the set's shape and byte totals are the thing to look at.
    if (const char * trace = std::getenv("GGML_HRX_HOST_STAGING_TRACE")) {
        if (std::atoi(trace) != 0) {
            // stderr, not GGML_LOG_INFO: the CLI's log sink drops INFO and WARN, and a trace nobody can read is
            // not a trace. Only with the switch on.
            size_t upload_bytes   = 0;
            size_t download_bytes = 0;
            for (const HostStagingBuffer & staging : prepared.host_staging) {
                std::fprintf(stderr, "hrx host staging: value %d %zu B upload=%d download=%d mapped=%d\n",
                             staging.value, staging.length, staging.upload ? 1 : 0, staging.download ? 1 : 0,
                             staging.source_host_buffer.valid() ? 1 : 0);
                upload_bytes += staging.upload ? staging.length : 0;
                download_bytes += staging.download ? staging.length : 0;
            }
            std::fprintf(stderr, "hrx host staging: %zu buffers, %zu B staged, %zu B uploaded, %zu B downloaded\n",
                         prepared.host_staging.size(), upload_bytes + download_bytes, upload_bytes, download_bytes);
            std::fflush(stderr);
        }
    }
    return CommandProgramBindings::from_bindings(std::move(materialized), status);
}

struct ProgramConstantImage {
    ValueId              value;
    std::string          name;
    std::vector<uint8_t> data;
    bool                 read = false;
};

static Status collect_program_constant_images(const CommandProgram & commands,
                                              std::vector<ProgramConstantImage> & images) {
    Status                                  status;
    std::unordered_map<int32_t, size_t>     image_by_value;
    for (const ConstantInitialization & initialization : commands.constant_initializations) {
        const TransientAllocation * allocation = find_transient_allocation(commands.transients, initialization.value);
        if (allocation == nullptr) {
            status.log("constant initialization %s references missing transient value %d", initialization.name.c_str(),
                       initialization.value.value);
            continue;
        }
        if (initialization.offset > allocation->size ||
            initialization.data.size() > allocation->size - initialization.offset) {
            status.log("constant initialization %s is outside transient allocation length %zu",
                       initialization.name.c_str(), allocation->size);
            continue;
        }

        ProgramConstantImage * image = nullptr;
        const auto             found = image_by_value.find(initialization.value.value);
        if (found == image_by_value.end()) {
            ProgramConstantImage next;
            next.value = initialization.value;
            next.name  = initialization.name;
            next.data.resize(allocation->size);
            image_by_value.emplace(initialization.value.value, images.size());
            images.push_back(std::move(next));
            image = &images.back();
        } else {
            image = &images[found->second];
        }

        std::copy(initialization.data.begin(), initialization.data.end(), image->data.begin() + initialization.offset);
    }
    return status;
}

static Status validate_program_constant_access(const CommandProgram &           commands,
                                               std::vector<ProgramConstantImage> & images) {
    Status                              status;
    std::unordered_map<int32_t, size_t> image_by_value;
    for (size_t i = 0; i < images.size(); ++i) {
        image_by_value.emplace(images[i].value.value, i);
    }

    auto validate_command_list = [&](const std::vector<Command> & command_list) {
        for (const Command & command : command_list) {
            for (const CommandBinding & binding : command.bindings) {
                const auto found = image_by_value.find(binding.value.value);
                if (found == image_by_value.end()) {
                    continue;
                }
                ProgramConstantImage & image = images[found->second];
                if (resource_access_writes(binding.access)) {
                    status.log(
                        "constant initialization %s is written by command %u; prepared constant buffer copy "
                               "support is required",
                               image.name.c_str(), command.ordinal);
                    continue;
                }
                image.read = true;
            }
        }
    };
    validate_command_list(commands.initialization_commands);
    validate_command_list(commands.commands);
    return status;
}

static PreparedProgramConstantBuffer make_program_constant_buffer(ValueId      value,
                                                                  std::string  name,
                                                                  hrx_buffer_t buffer,
                                                                  size_t       size) {
    PreparedProgramConstantBuffer result;
    result.value  = value;
    result.name   = std::move(name);
    result.buffer = buffer;
    result.size   = size;
    return result;
}

static Status bind_prepared_command_list_program_constants(const PreparedCommandProgram & prepared,
    std::vector<PreparedCommand> &              prepared_commands) {
    Status status;
    for (PreparedCommand & command : prepared_commands) {
        for (PreparedCommandBinding & binding : command.kernel.bindings) {
            for (const PreparedProgramConstantBuffer & constant : prepared.program_constants) {
                if (binding.binding.origin != CommandBindingOrigin::Transient ||
                    binding.binding.value != constant.value) {
                    continue;
                }
                if (binding.binding.offset > constant.size ||
                    binding.binding.length > constant.size - binding.binding.offset) {
                    status.log("%s is outside prepared constant %s length %zu",
                               format_command_binding(binding.binding).c_str(), constant.name.c_str(), constant.size);
                    continue;
                }
                binding.ref = { constant.buffer, binding.binding.offset, binding.binding.length };
                binding.binding.origin = CommandBindingOrigin::ProgramConstant;
            }
        }
    }
    return status;
}

static Status prepare_program_constant_buffers(const CommandProgramExecutionContext & context,
                                               const CommandProgram &                 commands,
                                               PreparedCommandProgram &               prepared) {
    Status status;
    if (commands.constant_initializations.empty()) {
        return status;
    }

    std::vector<ProgramConstantImage> images;
    status.append(collect_program_constant_images(commands, images));
    status.append(validate_program_constant_access(commands, images));
    if (!status.success()) {
        return status;
    }
    if (images.empty()) {
        return status;
    }
    if (context.device == nullptr) {
        status.log("missing HRX device for prepared constants");
        return status;
    }
    if (context.stream == nullptr) {
        status.log("missing HRX stream for prepared constants");
        return status;
    }

    hrx_buffer_params_t params = {
        HRX_MEMORY_TYPE_DEVICE_LOCAL,
        HRX_MEMORY_ACCESS_ALL,
        HRX_BUFFER_USAGE_DEFAULT,
    };
    for (const ProgramConstantImage & image : images) {
        if (!image.read) {
            continue;
        }
        hrx_buffer_t buffer = nullptr;
        if (ErrorResult error = take_status(hrx_allocator_allocate_buffer(hrx_device_allocator(context.device), params,
                                                                          image.data.size(), &buffer))) {
            status.log("allocate prepared constant %s: %s", image.name.c_str(), error->c_str());
            continue;
        }
        if (context.host_transfers == nullptr) {
            hrx_buffer_release(buffer);
            status.log("prepared constant %s requires a host transfer manager", image.name.c_str());
            continue;
        }
        Status upload_status =
            context.host_transfers->upload_synchronous(context.stream, image.data.data(), buffer, 0, image.data.size());
        if (!upload_status.success()) {
            hrx_buffer_release(buffer);
            status.log("upload prepared constant %s", image.name.c_str());
            status.append(upload_status);
            continue;
        }
        prepared.program_constants.push_back(
            make_program_constant_buffer(image.value, image.name, buffer, image.data.size()));
    }
    if (!status.success()) {
        return status;
    }

    status.append(bind_prepared_command_list_program_constants(prepared, prepared.initialization_commands));
    status.append(bind_prepared_command_list_program_constants(prepared, prepared.commands));
    return status;
}

static Status rebind_prepared_host_staging(const CommandProgramExecutionContext & context,
                                           const CommandProgramBindings &         bindings,
                                           PreparedCommandProgram &               prepared) {
    Status status;
    for (HostStagingBuffer & staging : prepared.host_staging) {
        const CommandProgramBinding * binding = bindings.find_by_value(ValueId(staging.value));
        if (binding == nullptr || binding->host_data == nullptr || binding->length != staging.length ||
            binding->offset > binding->capacity || binding->length > binding->capacity - binding->offset) {
            status.log("live host binding does not match prepared value %d", staging.value);
            continue;
        }
        staging.host_data = static_cast<uint8_t *>(binding->host_data) + binding->offset;
        staging.source_host_buffer = HostBufferRef{};
        if (staging.upload && context.host_buffers != nullptr) {
            staging.source_host_buffer = context.host_buffers->find(staging.host_data, staging.length);
        }
    }
    return status;
}

static Status rebind_prepared_host_weights(const CommandProgramExecutionContext & context,
                                           PreparedCommandProgram &               prepared) {
    Status status;
    if (prepared.resident_host_weights.empty()) {
        return status;
    }
    if (context.host_weights == nullptr || context.host_transfers == nullptr) {
        status.log("missing HRX host weight residency for a program that materialized weights");
        return status;
    }
    size_t refilled = 0;
    for (HostWeightBinding & resident : prepared.resident_host_weights) {
        if (resident.lease.valid()) {
            continue;
        }
        // Evicted since this program was prepared (the cache is bounded, see HostWeightCache::limit): put it back and
        // point the prepared bindings at the new buffer. The old one is gone, so nothing else may still reference it.
        HostWeightAcquireResult materialized =
            context.host_weights->acquire(context.device, context.stream, *context.host_transfers, resident.source,
                                          context.pool_budget);
        if (!materialized.valid()) {
            status.append(materialized.status);
            status.log("re-materialize resident host weight value %d failed", resident.value.value);
            continue;
        }
        // A prepared ref is [weight base + the command's own sub-offset] (command-program-resolver.cpp,
        // resolve_command_binding), so re-materialising has to *shift* the ref by the change in the weight's position,
        // not overwrite it with the new base. Overwriting pointed every sub-range binding at the start of the weight:
        // that is engine #788 - fine while nothing is evicted, garbage/NaN/segfault as soon as the budget makes the
        // cache evict and re-materialise (V4.1: 22.5 GiB working set against a 16384 MiB budget).
        const size_t previous_offset = resident.lease.offset();
        resident.lease              = std::move(materialized.lease);
        ++refilled;
        const hrx_buffer_t buffer = resident.lease.buffer();
        const size_t       offset = resident.lease.offset();
        for (std::vector<PreparedCommand> * list : { &prepared.initialization_commands, &prepared.commands }) {
            for (PreparedCommand & command : *list) {
                for (PreparedCommandBinding & binding : command.kernel.bindings) {
                    if (binding.binding.value != resident.value) {
                        continue;
                    }
                    if (binding.ref.offset >= previous_offset) {
                        binding.ref.offset = binding.ref.offset - previous_offset + offset;
                    } else {
                        // Not a ref this lease produced; leave it alone rather than inventing an offset.
                        status.log("resident host weight value %d has a ref below its own base", resident.value.value);
                    }
                    binding.ref.buffer = buffer;
                }
            }
        }
    }
    // engine #669 instrumentation: residency per execution. A miss here is a re-materialization, so (misses -
    // distinct weights) is churn, and resident_bytes vs the limit says whether the bound is holding.
    if (const char * trace = std::getenv("GGML_HRX_HOST_WEIGHT_TRACE")) {
        if (std::atoi(trace) != 0) {
            const HostWeightCacheStats stats = context.host_weights->stats();
            GGML_LOG_INFO("hrx host weights: refilled=%zu of %zu | hit=%llu miss=%llu evict=%llu resident=%.1f MiB "
                          "allocs=%zu limit=%.1f MiB\n",
                          refilled, prepared.resident_host_weights.size(), (unsigned long long) stats.hits,
                          (unsigned long long) stats.misses, (unsigned long long) stats.evictions,
                          stats.resident_bytes / (1024.0 * 1024.0), stats.allocation_count,
                          HostWeightCache::residency_limit() / (1024.0 * 1024.0));
        }
    }
    return status;
}

static Status upload_prepared_host_staging(const CommandProgramExecutionContext & context,
                                           const PreparedCommandProgram &         prepared) {
    Status status;
    if (prepared.host_staging.empty()) {
        return status;
    }
    if (context.host_transfers == nullptr) {
        status.log("missing HRX host transfer manager");
        return status;
    }
    const DebugSerialExecutionTrace debug(context);
    for (const HostStagingBuffer & staging : prepared.host_staging) {
        if (!staging.upload) {
            continue;
        }
        // A host download staged by an earlier replay is only published to host
        // memory by mark_stream_synchronized(); add_host_writeback merely queues
        // the memcpy. Uploading the same host memory before that has happened
        // would read the previous contents. The split scheduler computes splits
        // back to back and only synchronizes a backend when it inserts a
        // cross-backend input copy, so nothing else guarantees the ordering.
        if (context.graph_replay_state != nullptr && context.graph_replay_state->has_pending_host_writebacks()) {
            static thread_local WaitHistory writeback_wait_history;
            if (ErrorResult error =
                    take_status(stream_synchronize_sleeping(context.stream, writeback_wait_history))) {
                status.log("synchronize HRX stream before host-staging upload: %s", error->c_str());
                return status;
            }
            context.graph_replay_state->mark_stream_synchronized();
        }
        const std::string detail = debug.enabled() ? DebugSerialExecutionTrace::host_staging_detail(staging) :
                                                     std::string();
        if (!debug.sync("host-staging-upload-buffer-pre", detail)) {
            status.log("debug serial sync before host-staging upload failed for value %d", staging.value);
            return status;
        }
        Status upload_status;
        if (staging.source_host_buffer.valid()) {
            if (ErrorResult error = take_status(hrx_stream_copy_buffer(context.stream, staging.source_host_buffer.buffer(),
                                                                       staging.source_host_buffer.offset(),
                                                                       staging.buffer, 0, staging.length))) {
                upload_status.log("HRX host staging buffer copy failed: %s", error->c_str());
            }
        } else {
            upload_status =
                context.host_transfers->upload_async(context.stream, staging.host_data, staging.buffer, 0, staging.length);
        }
        status.append(upload_status);
        if (!debug.sync("host-staging-upload-buffer-post", detail)) {
            status.log("debug serial sync after host-staging upload failed for value %d", staging.value);
            return status;
        }
    }
    return status;
}

static void mark_graph_replay_synchronized(const CommandProgramExecutionContext & context) {
    if (context.graph_replay_state != nullptr) {
        context.graph_replay_state->mark_stream_synchronized();
    }
}

static Status enqueue_stream_execution_barrier(const CommandProgramExecutionContext & context, const char * label) {
    Status status;
    if (ErrorResult error = take_status(hrx_stream_execution_barrier(context.stream))) {
        status.log("%s failed: %s", label, error->c_str());
    }
    return status;
}

static Status flush_stream_commands(const CommandProgramExecutionContext & context, const char * label) {
    Status status;
    if (ErrorResult error = take_status(hrx_stream_flush(context.stream))) {
        status.log("%s failed: %s", label, error->c_str());
    }
    return status;
}

static Status wait_stream_commands(const CommandProgramExecutionContext & context, const char * label,
                                   const void * work) {
    Status status;
    if (ErrorResult error = take_status(stream_wait_sleeping(context.stream, wait_history_for(work)))) {
        status.log("%s failed: %s", label, error->c_str());
    }
    return status;
}

static Status download_prepared_host_staging(const CommandProgramExecutionContext & context,
                                             const PreparedCommandProgram &         prepared,
                                             bool                                   insert_barrier = true) {
    Status status;

    bool has_download = false;
    for (const HostStagingBuffer & staging : prepared.host_staging) {
        has_download = has_download || staging.download;
    }
    if (!has_download) {
        return status;
    }
    if (context.graph_replay_state == nullptr) {
        status.log("missing HRX stream completion state");
        return status;
    }
    if (insert_barrier) {
        Status barrier_status = enqueue_stream_execution_barrier(context, "insert HRX host download barrier");
        if (!barrier_status.success()) {
            return barrier_status;
        }
    }
    for (const HostStagingBuffer & staging : prepared.host_staging) {
        if (!staging.download) {
            continue;
        }
        hrx_buffer_t download_buffer = nullptr;
        void *       download_data   = nullptr;
        Status allocation_status =
            allocate_mapped_host_staging_buffer(context.device, staging.length, download_buffer, download_data);
        if (!allocation_status.success()) {
            status.log("allocate HRX host download staging buffer for value %d failed", staging.value);
            status.append(allocation_status);
            return status;
        }
        if (ErrorResult error = take_status(hrx_stream_copy_buffer(context.stream, staging.buffer, 0,
                                                                   download_buffer, 0, staging.length))) {
            status.log("HRX host download staging copy failed for value %d: %s", staging.value, error->c_str());
            hrx_buffer_release(download_buffer);
            return status;
        }
        context.graph_replay_state->add_host_writeback(staging.host_data, download_data, staging.length, download_buffer);
        hrx_buffer_release(download_buffer);
    }
    return status;
}

static PreparedCommand make_prepared_command_shape(const ResolvedCommand & command) {
    PreparedCommand prepared;
    prepared.ordinal               = command.ordinal;
    prepared.kind                  = command.kind;
    prepared.kernel.specialization = command.kernel;
    prepared.kernel.bindings.reserve(command.bindings.size());
    for (const ResolvedCommandBinding & binding : command.bindings) {
        prepared.kernel.bindings.push_back({
            binding.binding,
            { binding.ref.buffer, binding.ref.offset, binding.ref.length },
        });
    }
    return prepared;
}

static Status prepare_kernel_command(const CommandProgramExecutionContext & context,
                                     const ResolvedCommand &                command,
                                     PreparedCommand &                      prepared,
                                     KernelExecutableRef &                  executable_ref) {
    Status            status;
    const std::string command_context = format_resolved_command_context(command);
    if (command.kind != CommandKind::Kernel) {
        status.log("unsupported command kind in %s", command_context.c_str());
        return status;
    }
    Dispatch dispatch = build_dispatch(command);

    KernelResolveResult resolved =
        resolve_kernel_definition(*context.corpus, context.target, dispatch.kernel.kernel_id);
    if (!resolved.found()) {
        status.log("%s: %s", command_context.c_str(),
                   format_kernel_resolve_error(resolved, dispatch.kernel.kernel_id).c_str());
        return status;
    }

    prepared       = make_prepared_command_shape(command);
    executable_ref = context.kernel_executables->get_or_compile(
        { context.device, context.target }, *resolved.definition, dispatch, prepared.kernel.constants);
    if (!executable_ref.valid()) {
        status.log("failed to prepare %s", command_context.c_str());
        return status;
    }
    return status;
}

// GGML_HRX_LOG_DISPATCH_CSV=<path>: one CSV line per kernel dispatch that goes through the
// command-program path, carrying the GPU interval measured by the runtime's own queue clock
// (hrx_event timing), the launch geometry and the command ordinal. Graph replay bypasses this
// path, so a census run also sets GGML_HRX_DISABLE_GRAPH_REPLAY=1; every dispatch is then waited
// for, which inflates wall clock but not the GPU interval.
namespace {

struct DispatchLog {
    FILE *      file  = nullptr;
    hrx_event_t start = nullptr;
    hrx_event_t stop  = nullptr;
    uint64_t    index = 0;

    DispatchLog() {
        const char * path = std::getenv("GGML_HRX_LOG_DISPATCH_CSV");
        if (path == nullptr || path[0] == '\0') {
            return;
        }
        file = std::fopen(path, "w");
        if (file == nullptr) {
            return;
        }
        std::fprintf(file, "index,ordinal,family,kernel,grid_x,grid_y,grid_z,wg_x,wg_y,wg_z,gpu_ms\n");
        std::fflush(file);
    }
    ~DispatchLog() {
        if (file != nullptr) {
            std::fclose(file);
        }
    }
    bool enabled() const { return file != nullptr; }
    bool ready(hrx_device_t device) {
        if (start == nullptr && !hrx_status_is_ok(hrx_event_create(device, HRX_EVENT_FLAG_NONE, &start))) {
            return false;
        }
        if (stop == nullptr && !hrx_status_is_ok(hrx_event_create(device, HRX_EVENT_FLAG_NONE, &stop))) {
            return false;
        }
        return start != nullptr && stop != nullptr;
    }
};

DispatchLog & dispatch_log() {
    static DispatchLog log;
    return log;
}

}  // namespace

static bool execute_prepared_kernel_command(const CommandProgramExecutionContext & context,
                                            const PreparedCommand &                command) {
    const std::string command_context = format_prepared_command_context(command);
    if (command.kind != CommandKind::Kernel) {
        GGML_LOG_ERROR("%s: unsupported command kind in %s\n", __func__, command_context.c_str());
        return false;
    }
    if (command.kernel.executable == nullptr) {
        GGML_LOG_ERROR("%s: missing kernel executable for %s\n", __func__, command_context.c_str());
        return false;
    }

    std::vector<hrx_buffer_ref_t> refs;
    refs.reserve(command.kernel.bindings.size());
    for (const PreparedCommandBinding & binding : command.kernel.bindings) {
        refs.push_back({ binding.ref.buffer, binding.ref.offset, binding.ref.length });
    }

    const KernelExecutable & executable = *command.kernel.executable;
    hrx_dispatch_config_t    config     = {
        { command.kernel.launch.workgroup_count[0], command.kernel.launch.workgroup_count[1],
         command.kernel.launch.workgroup_count[2] },
        { command.kernel.launch.workgroup_size[0],  command.kernel.launch.workgroup_size[1],
         command.kernel.launch.workgroup_size[2]  },
        command.kernel.launch.subgroup_size,
    };
    DispatchLog & log_ref = dispatch_log();
    const bool    logged  = log_ref.enabled() && log_ref.ready(context.device) &&
                         hrx_status_is_ok(hrx_event_record(log_ref.start, context.stream));
    if (ErrorResult error = take_status(hrx_stream_dispatch(
            context.stream, executable.executable, executable.export_ordinal, &config, command.kernel.constants.data(),
            command.kernel.constants.size(), refs.data(), refs.size(), 0))) {
        GGML_LOG_ERROR("%s: failed to execute %s: %s\n", __func__, command_context.c_str(), error->c_str());
        return false;
    }
    if (logged) {
        float      gpu_ms   = -1.0f;
        const bool recorded = hrx_status_is_ok(hrx_event_record(log_ref.stop, context.stream));
        if (recorded) {
            (void) hrx_stream_flush(context.stream);
            (void) hrx_event_synchronize(log_ref.stop, HRX_WAIT_FLAG_NONE);
            if (!hrx_status_is_ok(hrx_event_elapsed_time(log_ref.start, log_ref.stop, &gpu_ms))) {
                gpu_ms = -1.0f;
            }
        }
        const KernelDefinition * definition =
            context.corpus != nullptr && context.target != nullptr ?
                resolve_kernel_definition(*context.corpus, context.target, command.kernel.specialization.kernel_id)
                    .definition :
                nullptr;
        std::fprintf(log_ref.file, "%llu,%u,%s,%s,%u,%u,%u,%u,%u,%u,%.6f\n",
                     (unsigned long long) log_ref.index++, (unsigned) command.ordinal,
                     definition != nullptr && definition->family != nullptr ? definition->family : "",
                     definition != nullptr && definition->name != nullptr ? definition->name : "unknown",
                     command.kernel.launch.workgroup_count[0], command.kernel.launch.workgroup_count[1],
                     command.kernel.launch.workgroup_count[2], command.kernel.launch.workgroup_size[0],
                     command.kernel.launch.workgroup_size[1], command.kernel.launch.workgroup_size[2], gpu_ms);
        std::fflush(log_ref.file);
    }
    return true;
}

static void prepare_command_list(const CommandProgramExecutionContext & context,
                                 const std::vector<ResolvedCommand> &   commands,
                                 std::vector<PreparedCommand> &         prepared_commands,
                                 std::vector<KernelExecutableRef> &     executable_refs,
                                 Status &                               status) {
    prepared_commands.reserve(commands.size());
    executable_refs.reserve(commands.size());
    for (const ResolvedCommand & command : commands) {
        PreparedCommand     prepared_command;
        KernelExecutableRef executable_ref;
        Status              command_status = prepare_kernel_command(context, command, prepared_command, executable_ref);
        if (command_status.success()) {
            prepared_commands.push_back(std::move(prepared_command));
            executable_refs.push_back(std::move(executable_ref));
        } else {
            status.append(command_status);
        }
    }
}

static bool prepare_kernel_launch(const PreparedCommand &             command,
                                  ggml_hrx_loom_jit_launch_config &   launch,
                                  Status &                            status) {
    const KernelExecutable & executable = *command.kernel.executable;
    if (executable.launch_program == nullptr) {
        launch = executable.launch;
        return true;
    }
    std::vector<int64_t> workload;
    workload.reserve(executable.workload_parameter_names.size());
    for (const std::string & name : executable.workload_parameter_names) {
        const auto item = command.kernel.specialization.integer_parameters.find(name);
        if (item == command.kernel.specialization.integer_parameters.end()) {
            status.log("dynamic workload scalar %s is missing", name.c_str());
            return false;
        }
        workload.push_back(item->second);
    }
    if (ErrorResult error = take_status(ggml_hrx_loom_jit_launch_program_evaluate(
            executable.launch_program, workload.empty() ? nullptr : workload.data(), workload.size(), &launch))) {
        status.log("evaluate launch: %s", error->c_str());
        return false;
    }
    return true;
}

static void materialize_command_list_executables(const CommandProgramExecutionContext &   context,
                                                 std::vector<PreparedCommand> &           prepared_commands,
                                                 const std::vector<KernelExecutableRef> & executable_refs,
                                                 Status &                                 status) {
    for (size_t i = 0; i < prepared_commands.size(); ++i) {
        PreparedCommand & command = prepared_commands[i];
        command.kernel.executable = context.kernel_executables->materialize(
            { context.device, context.target, context.compile_trace }, executable_refs[i], command.kernel.constants);
        if (command.kernel.executable == nullptr) {
            status.log("failed to prepare %s", format_prepared_command_context(command).c_str());
            continue;
        }
        if (!prepare_kernel_launch(command, command.kernel.launch, status)) {
            status.log("failed to prepare %s", format_prepared_command_context(command).c_str());
        }
    }
}

static bool bind_prepared_command_list_transients(const CommandProgram &              commands,
                                                  const TransientArenaAllocationRef & transient_allocation,
                                                  std::vector<PreparedCommand> &      prepared_commands) {
    for (PreparedCommand & command : prepared_commands) {
        for (PreparedCommandBinding & binding : command.kernel.bindings) {
            if (binding.binding.origin != CommandBindingOrigin::Transient) {
                continue;
            }
            const TransientAllocation * allocation =
                find_transient_allocation(commands.transients, binding.binding.value);
            if (allocation == nullptr) {
                GGML_LOG_ERROR("%s: %s has no transient allocation\n", __func__,
                               format_command_binding(binding.binding).c_str());
                return false;
            }
            if (binding.binding.offset > allocation->size ||
                binding.binding.length > allocation->size - binding.binding.offset ||
                commands.transients.arena_size > transient_allocation.capacity) {
                GGML_LOG_ERROR("%s: %s is outside transient arena\n", __func__,
                               format_command_binding(binding.binding).c_str());
                return false;
            }
            binding.ref = {
                transient_allocation.buffer,
                allocation->arena_offset + binding.binding.offset,
                binding.binding.length,
            };
        }
    }
    return true;
}

static bool execute_prepared_command_list_serial(const CommandProgramExecutionContext & context,
                                                 const std::vector<PreparedCommand> &   commands,
                                                 const char *                           list_kind,
                                                 size_t                                 program_command_count) {
    const DebugSerialExecutionTrace debug(context);
    const bool trace_list = debug.enabled() && debug.should_trace_program(program_command_count);
    if (trace_list) {
        debug.log("begin", "command-list",
                  DebugSerialExecutionTrace::list_detail(list_kind, commands.size(), program_command_count));
    }
    for (size_t i = 0; i < commands.size(); ++i) {
        const PreparedCommand & command         = commands[i];
        const bool        trace_command  = debug.enabled() && debug.should_trace_command(program_command_count, i);
        const std::string command_detail = trace_command ?
                                               DebugSerialExecutionTrace::command_detail(list_kind, commands.size(), i,
                                                                                        command) :
                                               std::string();
        if (!debug.sync("command-pre-dispatch", command_detail)) {
            return false;
        }
        if (trace_command) {
            debug.log("begin", "command-dispatch", command_detail);
        }
        if (!execute_prepared_kernel_command(context, command)) {
            return false;
        }
        if (trace_command) {
            debug.log("end", "command-dispatch", command_detail);
        }
        if (!debug.sync("command-post-dispatch", command_detail)) {
            return false;
        }
    }
    if (trace_list) {
        debug.log("end", "command-list",
                  DebugSerialExecutionTrace::list_detail(list_kind, commands.size(), program_command_count));
    }
    return true;
}

static bool execute_prepared_command_list(const CommandProgramExecutionContext & context,
                                          const std::vector<PreparedCommand> &   commands) {
    return execute_prepared_command_list_serial(context, commands, "main", commands.size());
}

struct GraphResourceState {
    size_t                        end         = 0;
    hrx_graph_node_t              last_writer = nullptr;
    std::vector<hrx_graph_node_t> readers;
};

class GraphDependencyPlanner {
  public:
    std::vector<hrx_graph_node_t> dependencies(const std::vector<PreparedCommandBinding> & bindings) const {
        std::vector<hrx_graph_node_t> result;
        for (const PreparedCommandBinding & binding : bindings) {
            collect_dependencies(binding.ref.buffer, binding.ref.offset, binding.ref.length,
                                 resource_access_writes(binding.binding.access), result);
        }
        return result;
    }

    void record(hrx_graph_node_t node, const std::vector<PreparedCommandBinding> & bindings) {
        for (const PreparedCommandBinding & binding : bindings) {
            update(node, binding.ref.buffer, binding.ref.offset, binding.ref.length,
                   resource_access_writes(binding.binding.access));
        }
    }

    void record(hrx_graph_node_t node, hrx_buffer_t buffer, size_t offset, size_t length, bool writes) {
        update(node, buffer, offset, length, writes);
    }

  private:
    using ResourceMap = std::map<size_t, GraphResourceState>;

    static size_t range_end(size_t offset, size_t length) {
        return length > std::numeric_limits<size_t>::max() - offset ? std::numeric_limits<size_t>::max() :
                                                                      offset + length;
    }

    static void append_unique(std::vector<hrx_graph_node_t> & nodes, hrx_graph_node_t node) {
        if (node != nullptr && std::find(nodes.begin(), nodes.end(), node) == nodes.end()) {
            nodes.push_back(node);
        }
    }

    static void split(ResourceMap & ranges, size_t offset) {
        auto upper = ranges.upper_bound(offset);
        if (upper == ranges.begin()) {
            return;
        }
        auto current = std::prev(upper);
        if (offset <= current->first || offset >= current->second.end) {
            return;
        }
        GraphResourceState right = current->second;
        current->second.end      = offset;
        ranges.emplace(offset, std::move(right));
    }

    void collect_dependencies(hrx_buffer_t                    buffer,
                              size_t                          offset,
                              size_t                          length,
                              bool                            writes,
                              std::vector<hrx_graph_node_t> & result) const {
        if (buffer == nullptr || length == 0) {
            return;
        }
        const auto resource = resources_.find(buffer);
        if (resource == resources_.end()) {
            return;
        }
        const size_t end   = range_end(offset, length);
        auto         range = resource->second.upper_bound(offset);
        if (range != resource->second.begin()) {
            --range;
            if (range->second.end <= offset) {
                ++range;
            }
        }
        for (; range != resource->second.end() && range->first < end; ++range) {
            append_unique(result, range->second.last_writer);
            if (writes) {
                for (hrx_graph_node_t reader : range->second.readers) {
                    append_unique(result, reader);
                }
            }
        }
    }

    void update(hrx_graph_node_t node, hrx_buffer_t buffer, size_t offset, size_t length, bool writes) {
        if (buffer == nullptr || length == 0) {
            return;
        }
        const size_t  end    = range_end(offset, length);
        ResourceMap & ranges = resources_[buffer];
        split(ranges, offset);
        split(ranges, end);

        size_t cursor = offset;
        auto   range  = ranges.lower_bound(offset);
        while (cursor < end) {
            if (range == ranges.end() || range->first > cursor) {
                const size_t       gap_end = range == ranges.end() ? end : std::min(end, range->first);
                GraphResourceState state;
                state.end = gap_end;
                if (writes) {
                    state.last_writer = node;
                } else {
                    state.readers.push_back(node);
                }
                ranges.emplace(cursor, std::move(state));
                cursor = gap_end;
                continue;
            }

            if (writes) {
                range->second.last_writer = node;
                range->second.readers.clear();
            } else {
                append_unique(range->second.readers, node);
            }
            cursor = range->second.end;
            ++range;
        }
    }

    std::unordered_map<hrx_buffer_t, ResourceMap> resources_;
};

static Status record_completion_counter_fill(hrx_graph_t                         graph,
                                             GraphDependencyPlanner &            dependencies,
                                             const CommandProgram &              commands,
                                             const TransientArenaAllocationRef & allocation) {
    Status status;
    if (commands.completion_counters.byte_count == 0) {
        return status;
    }
    if (allocation.buffer == nullptr) {
        status.log("command program has completion counters without a transient arena allocation");
        return status;
    }
    if (commands.completion_counters.arena_offset > commands.transients.arena_size ||
        commands.completion_counters.byte_count >
            commands.transients.arena_size - commands.completion_counters.arena_offset) {
        status.log("completion counter graph fill is outside transient arena length %zu",
                   commands.transients.arena_size);
        return status;
    }

    // hrx-system 5fbb30ba84 added `region` (the useful bytes inside dst). An all-zero region is normalized to a
    // zero-length row (libhrx graph.c), i.e. a fill of NOTHING - the old three-field form filled all of dst. Left
    // zero, the completion counters were never reset in graph replay, and every kernel that relies on the runtime
    // zeroing them (the HIP gemv_add_norm last-workgroup norm) read stale counts: NaN / garbage decode on Qwen3.
    hrx_graph_fill_buffer_node_attrs_t attrs = {};
    attrs.dst                = { allocation.buffer, commands.completion_counters.arena_offset,
                                 commands.completion_counters.byte_count };
    attrs.pattern            = 0;
    attrs.pattern_size       = sizeof(uint32_t);
    attrs.region.row_length  = commands.completion_counters.byte_count;
    attrs.region.row_count   = 1;
    attrs.region.slice_count = 1;
    hrx_graph_node_t node = nullptr;
    if (ErrorResult error = take_status(hrx_graph_add_fill_buffer_node(graph, nullptr, 0, &attrs, &node))) {
        status.log("record completion counter fill: %s", error->c_str());
        return status;
    }
    dependencies.record(node, allocation.buffer, commands.completion_counters.arena_offset,
                        commands.completion_counters.byte_count, true);
    return status;
}

static Status record_prepared_kernel_command(hrx_graph_t                  graph,
                                             GraphDependencyPlanner & dependencies,
                                             const PreparedCommand &      command) {
    Status status;
    const std::string command_context = format_prepared_command_context(command);
    if (command.kind != CommandKind::Kernel) {
        status.log("unsupported command kind in %s", command_context.c_str());
        return status;
    }
    if (command.kernel.executable == nullptr) {
        status.log("missing kernel executable for %s", command_context.c_str());
        return status;
    }

    std::vector<hrx_buffer_ref_t> refs;
    refs.reserve(command.kernel.bindings.size());
    for (const PreparedCommandBinding & binding : command.kernel.bindings) {
        if (binding.ref.buffer == nullptr) {
            status.log("%s has unbound buffer in %s", format_command_binding(binding.binding).c_str(),
                       command_context.c_str());
            continue;
        }
        refs.push_back({ binding.ref.buffer, binding.ref.offset, binding.ref.length });
    }
    if (!status.success()) {
        return status;
    }

    const KernelExecutable & executable = *command.kernel.executable;
    hrx_graph_kernel_node_attrs_t attrs = {
        executable.executable,
        executable.export_ordinal,
        {
            { command.kernel.launch.workgroup_count[0], command.kernel.launch.workgroup_count[1],
              command.kernel.launch.workgroup_count[2] },
            { command.kernel.launch.workgroup_size[0], command.kernel.launch.workgroup_size[1],
              command.kernel.launch.workgroup_size[2] },
            command.kernel.launch.subgroup_size,
        },
        command.kernel.constants.data(),
        command.kernel.constants.size(),
        refs.data(),
        refs.size(),
    };
    const std::vector<hrx_graph_node_t> dependency_nodes = dependencies.dependencies(command.kernel.bindings);
    hrx_graph_node_t node = nullptr;
    if (ErrorResult error = take_status(
            hrx_graph_add_kernel_node(graph, dependency_nodes.data(), dependency_nodes.size(), &attrs, &node))) {
        status.log("record %s: %s", command_context.c_str(), error->c_str());
        return status;
    }
    dependencies.record(node, command.kernel.bindings);
    return status;
}

static Status record_prepared_command_list(hrx_graph_t                        graph,
                                           GraphDependencyPlanner &             dependencies,
                                           const std::vector<PreparedCommand> & commands,
                                           size_t &                           dispatch_count) {
    Status status;
    for (const PreparedCommand & command : commands) {
        Status command_status = record_prepared_kernel_command(graph, dependencies, command);
        if (!command_status.success()) {
            status.append(command_status);
            return status;
        }
        ++dispatch_count;
    }
    return status;
}

static void retain_prepared_command_list_resources(const std::vector<PreparedCommand> &         commands,
                                                   std::unordered_map<hrx_buffer_t, bool> &     retained_buffers,
                                                   std::unordered_map<hrx_executable_t, bool> & retained_executables,
                                                   RecordedCommandGraph &                       recorded) {
    for (const PreparedCommand & command : commands) {
        if (command.kernel.executable != nullptr && command.kernel.executable->executable != nullptr &&
            retained_executables.emplace(command.kernel.executable->executable, true).second) {
            hrx_executable_retain(command.kernel.executable->executable);
            recorded.retained_executables.push_back(command.kernel.executable->executable);
        }
        for (const PreparedCommandBinding & binding : command.kernel.bindings) {
            if (binding.ref.buffer != nullptr && retained_buffers.emplace(binding.ref.buffer, true).second) {
                hrx_buffer_retain(binding.ref.buffer);
                recorded.retained_buffers.push_back(binding.ref.buffer);
            }
        }
    }
}

static void retain_prepared_command_graph_resources(const PreparedCommandProgram &      prepared,
                                                    const TransientArenaAllocationRef & allocation,
                                                    RecordedCommandGraph &              recorded) {
    std::unordered_map<hrx_buffer_t, bool>     retained_buffers;
    std::unordered_map<hrx_executable_t, bool> retained_executables;
    if (allocation.buffer != nullptr) {
        hrx_buffer_retain(allocation.buffer);
        recorded.retained_buffers.push_back(allocation.buffer);
        retained_buffers.emplace(allocation.buffer, true);
    }
    retain_prepared_command_list_resources(prepared.initialization_commands, retained_buffers, retained_executables,
                                           recorded);
    retain_prepared_command_list_resources(prepared.commands, retained_buffers, retained_executables, recorded);
}

static RecordedCommandGraph record_prepared_command_graph(const CommandProgramExecutionContext & context,
                                                          const CommandProgram &                 commands,
                                                          const PreparedCommandProgram &         prepared,
                                                          const TransientArenaAllocationRef &    allocation) {
    RecordedCommandGraph recorded;
    if (context.device == nullptr) {
        recorded.status.log("missing HRX device for graph replay");
        return recorded;
    }

    hrx_graph_t graph = nullptr;
    if (ErrorResult error = take_status(hrx_graph_create(context.device, 0, &graph))) {
        recorded.status.log("create HRX graph replay: %s", error->c_str());
        return recorded;
    }
    recorded.graph = graph;

    GraphDependencyPlanner dependencies;
    recorded.status.append(record_completion_counter_fill(recorded.graph, dependencies, commands, allocation));
    if (!recorded.status.success()) {
        return recorded;
    }
    recorded.status.append(record_prepared_command_list(recorded.graph, dependencies, prepared.initialization_commands,
                                                        recorded.dispatch_count));
    if (!recorded.status.success()) {
        return recorded;
    }
    const std::vector<PreparedCommand> ordered = order_prepared_commands_for_graph(prepared.commands);  // graph-record-order.h
    recorded.status.append(
        record_prepared_command_list(recorded.graph, dependencies, ordered.empty() ? prepared.commands : ordered, recorded.dispatch_count));
    if (!recorded.status.success()) {
        return recorded;
    }

    // Unretained HRX command buffers require graph-lifetime resources.
    retain_prepared_command_graph_resources(prepared, allocation, recorded);

    hrx_graph_exec_t exec = nullptr;
    // hrx_graph_instantiate takes the queue the exec runs on now (a graph exec used to be device-wide). This replay is
    // launched on context.stream, so the stream's own queue is the exact binding -- and it is the same queue the
    // dispatches in the graph were recorded against.
    if (ErrorResult error = take_status(hrx_graph_instantiate(recorded.graph, hrx_stream_get_queue(context.stream), 0, &exec))) {
        recorded.status.log("instantiate HRX graph replay: %s", error->c_str());
        return recorded;
    }
    recorded.exec = exec;
    recorded.bound_transient_arena_allocation_id = prepared.bound_transient_arena_allocation_id;
    return recorded;
}

static bool execute_prepared_kernel_command_via_graph(const CommandProgramExecutionContext & context,
                                                      const PreparedCommand &                command) {
    hrx_graph_t graph = nullptr;
    if (take_status(hrx_graph_create(context.device, 0, &graph))) {
        return false;
    }
    GraphDependencyPlanner dependencies;
    Status                 status = record_prepared_kernel_command(graph, dependencies, command);
    hrx_graph_exec_t       exec   = nullptr;
    if (status.success()) {
        if (ErrorResult error = take_status(hrx_graph_instantiate(graph, hrx_stream_get_queue(context.stream), 0, &exec))) {
            status.log("instantiate diagnostic graph: %s", error->c_str());
        }
    }
    if (status.success()) {
        if (ErrorResult error = take_status(hrx_graph_exec_launch(exec, context.stream))) {
            status.log("launch diagnostic graph: %s", error->c_str());
        }
    }
    if (status.success()) {
        if (ErrorResult error = take_status(hrx_stream_synchronize(context.stream))) {
            status.log("synchronize diagnostic graph: %s", error->c_str());
        }
    }
    if (exec != nullptr) {
        hrx_graph_exec_release(exec);
    }
    hrx_graph_release(graph);
    return status.success();
}

static bool execute_prepared_command_prefix_via_graph(const CommandProgramExecutionContext & context,
                                                      const std::vector<PreparedCommand> &   commands,
                                                      size_t                                 prefix_count) {
    if (prefix_count == 0 || prefix_count > commands.size()) {
        return prefix_count == 0;
    }

    hrx_graph_t graph = nullptr;
    if (take_status(hrx_graph_create(context.device, 0, &graph))) {
        return false;
    }
    GraphDependencyPlanner dependencies;
    Status                 status;
    for (size_t i = 0; i < prefix_count && status.success(); ++i) {
        status.append(record_prepared_kernel_command(graph, dependencies, commands[i]));
    }

    hrx_graph_exec_t exec = nullptr;
    if (status.success()) {
        if (ErrorResult error = take_status(hrx_graph_instantiate(graph, hrx_stream_get_queue(context.stream), 0, &exec))) {
            status.log("instantiate diagnostic prefix graph: %s", error->c_str());
        }
    }
    if (status.success()) {
        if (ErrorResult error = take_status(hrx_graph_exec_launch(exec, context.stream))) {
            status.log("launch diagnostic prefix graph: %s", error->c_str());
        }
    }
    if (status.success()) {
        if (ErrorResult error = take_status(hrx_stream_synchronize(context.stream))) {
            status.log("synchronize diagnostic prefix graph: %s", error->c_str());
        }
    }
    if (exec != nullptr) {
        hrx_graph_exec_release(exec);
    }
    hrx_graph_release(graph);
    return status.success();
}

}  // namespace

CommandProgramWeightDemands collect_command_program_weight_demands(const CommandProgram & commands,
                                                                  const CommandProgramBindings & bindings) {
    return collect_weight_demands(commands, bindings, collect_graph_value_access(commands));
}

bool debug_serial_command_execution_enabled() {
    return environment_flag_enabled("GGML_HRX_DEBUG_SERIAL_EXECUTION");
}

PreparedCommandProgram prepare_command_program(const CommandProgramExecutionContext & context,
                                               const CommandProgram &                 commands,
                                               const CommandProgramBindings &         bindings) {
    PreparedCommandProgram prepared;
    prepared.status = command_program_metadata_context_valid(context);
    if (!prepared.status.success()) {
        return prepared;
    }

    const VerificationResult verification = verify_command_program(commands, *context.corpus, context.target);
    if (!verification.valid()) {
        prepared.status.append(verification.status);
        return prepared;
    }
    if (!bindings.valid()) {
        prepared.status.append(bindings.status);
        return prepared;
    }

    TransientArenaAllocationRef transient_allocation;
    prepared.status = ensure_transient_arena(context, commands, transient_allocation);
    if (!prepared.status.success()) {
        return prepared;
    }

    prepared.status = command_program_preparation_context_valid(context);
    if (!prepared.status.success()) {
        return prepared;
    }

    const CommandProgramBindings materialized_bindings =
        materialize_host_bindings(context, commands, bindings, prepared);
    if (!materialized_bindings.valid()) {
        prepared.status.append(materialized_bindings.status);
        return prepared;
    }

    const TransientArenaAllocationRef * transient_allocation_ptr =
        commands.transients.arena_size == 0 ? nullptr : &transient_allocation;
    const ResolvedCommandProgram resolved =
        resolve_command_program_bindings(commands, materialized_bindings, transient_allocation_ptr);
    if (!resolved.valid()) {
        prepared.status.append(resolved.status);
        return prepared;
    }
    std::vector<KernelExecutableRef> initialization_executable_refs;
    std::vector<KernelExecutableRef> command_executable_refs;
    prepare_command_list(context, resolved.initialization_commands, prepared.initialization_commands,
                         initialization_executable_refs, prepared.status);
    prepare_command_list(context, resolved.commands, prepared.commands, command_executable_refs, prepared.status);
    materialize_command_list_executables(context, prepared.initialization_commands, initialization_executable_refs,
                                         prepared.status);
    materialize_command_list_executables(context, prepared.commands, command_executable_refs, prepared.status);
    prepared.bound_transient_arena_allocation_id = transient_allocation.allocation_id;
    if (prepared.status.success()) {
        prepared.status.append(prepare_program_constant_buffers(context, commands, prepared));
    }
    return prepared;
}

bool bind_prepared_command_program_transients(const CommandProgram &              commands,
                                              const TransientArenaAllocationRef & transient_allocation,
                                              PreparedCommandProgram &            prepared) {
    if (!prepared.valid()) {
        return false;
    }
    if (commands.transients.arena_size == 0) {
        prepared.bound_transient_arena_allocation_id = kInvalidTransientArenaAllocationId;
        return true;
    }
    if (transient_allocation.buffer == nullptr ||
        transient_allocation.allocation_id == kInvalidTransientArenaAllocationId) {
        GGML_LOG_ERROR("%s: missing transient arena allocation\n", __func__);
        return false;
    }
    if (prepared.bound_transient_arena_allocation_id == transient_allocation.allocation_id) {
        return true;
    }
    if (!bind_prepared_command_list_transients(commands, transient_allocation, prepared.initialization_commands) ||
        !bind_prepared_command_list_transients(commands, transient_allocation, prepared.commands)) {
        return false;
    }
    prepared.bound_transient_arena_allocation_id = transient_allocation.allocation_id;
    return true;
}

bool bind_and_execute_prepared_command_program(const CommandProgramExecutionContext & context,
                                               const CommandProgram &                 commands,
                                               const CommandProgramBindings &         bindings,
                                               PreparedCommandProgram &               prepared) {
    if (!prepared.valid()) {
        return execute_prepared_command_program(context, prepared);
    }
    // engine #669: the arena may not reuse a slot for the length of this execution (see begin_execution).
    HostWeightExecutionScope residency_scope(context.host_weights);
    const DebugSerialExecutionTrace debug(context, commands);
    debug.log_program_begin();
    HRX_DEBUG_SERIAL_SYNC(debug, "host-staging-rebind-pre");
    {
        // engine #572: the prepared path is where the server's time goes, and it had no phases at all.
        const HostGapScope scope("prep.rebind");
        Status             rebind_status = rebind_prepared_host_staging(context, bindings, prepared);
        if (!rebind_status.success()) {
            GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(rebind_status));
            return false;
        }
        Status weight_rebind_status = rebind_prepared_host_weights(context, prepared);
        if (!weight_rebind_status.success()) {
            GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(weight_rebind_status));
            return false;
        }
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "host-staging-rebind-post");
    if (commands.transients.arena_size == 0) {
        HRX_DEBUG_SERIAL_SYNC(debug, "constant-initialization-pre");
        Status status;
        {
            const HostGapScope scope("prep.const");
            status = initialize_command_program_constants(context, commands, {}, prepared);
        }
        if (!status.success()) {
            GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(status));
            return false;
        }
        HRX_DEBUG_SERIAL_SYNC(debug, "constant-initialization-post");
        HRX_DEBUG_SERIAL_SYNC(debug, "completion-counter-initialization-pre");
        status = initialize_command_program_completion_counters(context, commands, {});
        if (!status.success()) {
            GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(status));
            return false;
        }
        HRX_DEBUG_SERIAL_SYNC(debug, "completion-counter-initialization-post");
        HRX_DEBUG_SERIAL_SYNC(debug, "transient-bind-pre");
        if (!bind_prepared_command_program_transients(commands, {}, prepared)) {
            return false;
        }
        HRX_DEBUG_SERIAL_SYNC(debug, "transient-bind-post");
        const bool success = execute_prepared_command_program(context, prepared);
        debug.log_program_end(success);
        return success;
    }

    Status status = command_program_transient_context_valid(context, commands);
    if (!status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(status));
        return false;
    }

    HRX_DEBUG_SERIAL_SYNC(debug, "transient-arena-acquire-pre");
    TransientArena::AllocationLease lease = context.transient_arena->acquire_allocation_lease();
    {
        const HostGapScope scope("prep.transient");
        status = lease.ensure_capacity(context.device, context.stream, commands.transients.arena_size,
                                                            context.pool_budget);
    }
    if (!status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(status));
        return false;
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "transient-arena-acquire-post");
    HRX_DEBUG_SERIAL_SYNC(debug, "transient-bind-pre");
    if (!bind_prepared_command_program_transients(commands, lease.current_allocation(), prepared)) {
        return false;
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "transient-bind-post");
    HRX_DEBUG_SERIAL_SYNC(debug, "constant-initialization-pre");
    {
        const HostGapScope scope("prep.const");
        status = initialize_command_program_constants(context, commands, lease.current_allocation(), prepared);
    }
    if (!status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(status));
        return false;
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "constant-initialization-post");
    HRX_DEBUG_SERIAL_SYNC(debug, "completion-counter-initialization-pre");
    status = initialize_command_program_completion_counters(context, commands, lease.current_allocation());
    if (!status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(status));
        return false;
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "completion-counter-initialization-post");
    const bool success = execute_prepared_command_program(context, prepared);
    debug.log_program_end(success);
    return success;
}

RecordedCommandGraphExecutionResult bind_and_launch_recorded_command_graph(
    const CommandProgramExecutionContext & context,
    const CommandProgram &                 commands,
    const CommandProgramBindings &         bindings,
    PreparedCommandProgram &               prepared,
    RecordedCommandGraph &                 recorded) {
    const HostGapScope                  function_scope("replay.total");
    // engine #669: the arena may not reuse a slot for the length of this execution (see begin_execution).
    HostWeightExecutionScope            residency_scope(context.host_weights);
    RecordedCommandGraphExecutionResult result;
    result.event = HrxGraphReplayEvent::Ineligible;

    if (!prepared.valid()) {
        result.status.append(prepared.status);
        if (result.status.success()) {
            result.status.log("invalid prepared command program");
        }
        return result;
    }
    if (!prepared_execution_context_valid(context)) {
        result.status.log("missing HRX stream");
        result.event = HrxGraphReplayEvent::BuildFailed;
        return result;
    }

    Status rebind_status;
    {
        const HostGapScope scope("replay.rebind");
        rebind_status = rebind_prepared_host_staging(context, bindings, prepared);
    }
    if (!rebind_status.success()) {
        result.status.append(rebind_status);
        result.event = HrxGraphReplayEvent::BuildFailed;
        return result;
    }
    Status weight_rebind_status;
    {
        const HostGapScope scope("replay.rebind-weights");
        weight_rebind_status = rebind_prepared_host_weights(context, prepared);
    }
    if (!weight_rebind_status.success()) {
        result.status.append(weight_rebind_status);
        result.event = HrxGraphReplayEvent::BuildFailed;
        return result;
    }

    TransientArenaAllocationRef transient_allocation;
    TransientArena::AllocationLease lease;
    if (commands.transients.arena_size == 0) {
        const HostGapScope scope("replay.transient");
        if (!bind_prepared_command_program_transients(commands, {}, prepared)) {
            result.status.log("bind transient-free prepared command program failed");
            result.event = HrxGraphReplayEvent::BuildFailed;
            return result;
        }
    } else {
        Status status = command_program_transient_context_valid(context, commands);
        if (!status.success()) {
            result.status.append(status);
            result.event = HrxGraphReplayEvent::BuildFailed;
            return result;
        }
        {
            const HostGapScope scope("replay.transient");
            lease  = context.transient_arena->acquire_allocation_lease();
            status = lease.ensure_capacity(context.device, context.stream, commands.transients.arena_size,
                                                            context.pool_budget);
            if (status.success()) {
                transient_allocation = lease.current_allocation();
                if (!bind_prepared_command_program_transients(commands, transient_allocation, prepared)) {
                    status.log("bind prepared command program transients for graph replay failed");
                }
            }
        }
        if (!status.success()) {
            result.status.append(status);
            result.event = HrxGraphReplayEvent::BuildFailed;
            return result;
        }
    }

    const bool had_recorded = recorded.valid();

    const char * diagnostic_kernel = std::getenv("GGML_HRX_DIAGNOSTIC_GRAPH_KERNEL_ID");
    if (diagnostic_kernel != nullptr && diagnostic_kernel[0] != '\0') {
        const uint64_t diagnostic_graph_kernel_id = std::strtoull(diagnostic_kernel, nullptr, 0);
        Status         diagnostic_upload_status   = upload_prepared_host_staging(context, prepared);
        if (!diagnostic_upload_status.success()) {
            result.status.append(diagnostic_upload_status);
            result.event = HrxGraphReplayEvent::LaunchFailed;
            return result;
        }
        auto execute_diagnostic_list = [&](const std::vector<PreparedCommand> & command_list) {
            for (const PreparedCommand & command : command_list) {
                const bool ok = (diagnostic_graph_kernel_id == 0 ||
                                 command.kernel.specialization.kernel_id == diagnostic_graph_kernel_id) ?
                                    execute_prepared_kernel_command_via_graph(context, command) :
                                    execute_prepared_kernel_command(context, command);
                if (!ok) {
                    return false;
                }
            }
            return true;
        };
        if (!execute_diagnostic_list(prepared.initialization_commands) || !execute_diagnostic_list(prepared.commands)) {
            result.status.log("diagnostic mixed graph execution failed");
            result.event = HrxGraphReplayEvent::LaunchFailed;
            return result;
        }
        result.success = true;
        return result;
    }

    const char * diagnostic_program_size = std::getenv("GGML_HRX_DIAGNOSTIC_GRAPH_PROGRAM_COMMANDS");
    const char * diagnostic_prefix       = std::getenv("GGML_HRX_DIAGNOSTIC_GRAPH_PREFIX_COMMANDS");
    if (diagnostic_program_size != nullptr && diagnostic_program_size[0] != '\0' && diagnostic_prefix != nullptr &&
        diagnostic_prefix[0] != '\0') {
        const size_t target_size   = std::strtoull(diagnostic_program_size, nullptr, 0);
        const size_t prefix_size   = std::strtoull(diagnostic_prefix, nullptr, 0);
        Status       upload_status = upload_prepared_host_staging(context, prepared);
        if (!upload_status.success()) {
            result.status.append(upload_status);
            result.event = HrxGraphReplayEvent::LaunchFailed;
            return result;
        }

        bool ok = execute_prepared_command_list(context, prepared.initialization_commands);
        if (ok && prepared.commands.size() == target_size) {
            ok = execute_prepared_command_prefix_via_graph(context, prepared.commands, prefix_size);
            for (size_t i = prefix_size; ok && i < prepared.commands.size(); ++i) {
                ok = execute_prepared_kernel_command(context, prepared.commands[i]);
            }
        } else if (ok) {
            ok = execute_prepared_command_list(context, prepared.commands);
        }
        if (!ok) {
            result.status.log("diagnostic prefix graph execution failed");
            result.event = HrxGraphReplayEvent::LaunchFailed;
            return result;
        }
        Status download_status = download_prepared_host_staging(context, prepared);
        if (!download_status.success()) {
            result.status.append(download_status);
            result.event = HrxGraphReplayEvent::LaunchFailed;
            return result;
        }
        result.success = true;
        return result;
    }

    result.transient_allocation_changed =
        had_recorded && recorded.bound_transient_arena_allocation_id != prepared.bound_transient_arena_allocation_id;
    if (!had_recorded || result.transient_allocation_changed) {
        result.event = result.transient_allocation_changed ? HrxGraphReplayEvent::RebuildTransient :
                                                             HrxGraphReplayEvent::MissBuild;
        const uint64_t build_start_ns = hrx_graph_replay_now_ns();
        RecordedCommandGraph rebuilt = record_prepared_command_graph(context, commands, prepared, transient_allocation);
        result.build_ns              = hrx_graph_replay_now_ns() - build_start_ns;
        if (!rebuilt.valid()) {
            result.status.append(rebuilt.status);
            result.event = HrxGraphReplayEvent::BuildFailed;
            return result;
        }
        recorded = std::move(rebuilt);
    } else {
        result.event = HrxGraphReplayEvent::Hit;
    }

    const uint64_t launch_start_ns = hrx_graph_replay_now_ns();
    Status upload_status;
    {
        const HostGapScope scope("replay.upload");
        upload_status = upload_prepared_host_staging(context, prepared);
    }
    if (!upload_status.success()) {
        result.launch_ns = hrx_graph_replay_now_ns() - launch_start_ns;
        result.status.append(upload_status);
        result.event = HrxGraphReplayEvent::LaunchFailed;
        return result;
    }
    ErrorResult launch_error;
    {
        const HostGapScope scope("replay.launch");
        launch_error = take_status(hrx_graph_exec_launch(recorded.exec, context.stream));
    }
    if (launch_error) {
        result.launch_ns = hrx_graph_replay_now_ns() - launch_start_ns;
        result.status.log("launch HRX graph replay: %s", launch_error->c_str());
        result.event = HrxGraphReplayEvent::LaunchFailed;
        return result;
    }
    Status replay_flush_status;
    {
        const HostGapScope scope("replay.flush");
        replay_flush_status = flush_stream_commands(context, "flush HRX graph replay commands");
    }
    if (!replay_flush_status.success()) {
        result.launch_ns = hrx_graph_replay_now_ns() - launch_start_ns;
        result.status.append(replay_flush_status);
        result.event = HrxGraphReplayEvent::LaunchFailed;
        return result;
    }
    Status replay_wait_status;
    {
        const HostGapScope scope("replay.wait");  // device time plus the wake-up latency
        replay_wait_status = wait_stream_commands(context, "wait for HRX graph replay commands", recorded.exec);
    }
    if (!replay_wait_status.success()) {
        result.launch_ns = hrx_graph_replay_now_ns() - launch_start_ns;
        result.status.append(replay_wait_status);
        result.event = HrxGraphReplayEvent::LaunchFailed;
        return result;
    }
    const char * diagnostic_sync_size = std::getenv("GGML_HRX_DIAGNOSTIC_GRAPH_SYNC_PROGRAM_COMMANDS");
    const bool   diagnostic_sync      = std::getenv("GGML_HRX_DIAGNOSTIC_GRAPH_SYNC") != nullptr ||
                                 (diagnostic_sync_size != nullptr && diagnostic_sync_size[0] != '\0' &&
                                  recorded.dispatch_count == std::strtoull(diagnostic_sync_size, nullptr, 0));
    if (diagnostic_sync) {
        if (ErrorResult error = take_status(hrx_stream_synchronize(context.stream))) {
            result.launch_ns = hrx_graph_replay_now_ns() - launch_start_ns;
            result.status.log("synchronize diagnostic graph replay: %s", error->c_str());
            result.event = HrxGraphReplayEvent::LaunchFailed;
            return result;
        }
        mark_graph_replay_synchronized(context);
    }
    Status download_status;
    {
        const HostGapScope scope("replay.download");
        download_status = download_prepared_host_staging(context, prepared, false);
    }
    if (!download_status.success()) {
        result.launch_ns = hrx_graph_replay_now_ns() - launch_start_ns;
        result.status.append(download_status);
        result.event = HrxGraphReplayEvent::LaunchFailed;
        return result;
    }
    result.launch_ns      = hrx_graph_replay_now_ns() - launch_start_ns;
    result.dispatch_count = recorded.dispatch_count;
    result.success        = true;
    return result;
}

bool execute_prepared_command_program(const CommandProgramExecutionContext & context,
                                      const PreparedCommandProgram &         commands) {
    if (!commands.valid()) {
        GGML_LOG_ERROR("%s: invalid HRX prepared command program: %s\n", __func__, status_first_error(commands.status));
        return false;
    }
    if (!prepared_execution_context_valid(context)) {
        return false;
    }
    const DebugSerialExecutionTrace debug(context, commands);
    HRX_DEBUG_SERIAL_SYNC(debug, "host-staging-upload-pre");
    Status upload_status;
    {
        const HostGapScope scope("prep.upload");
        upload_status = upload_prepared_host_staging(context, commands);
    }
    if (!upload_status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(upload_status));
        return false;
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "host-staging-upload-post");
    bool init_ok = false;
    {
        const HostGapScope scope("prep.init");
        init_ok = execute_prepared_command_list_serial(context, commands.initialization_commands, "init",
                                                       commands.commands.size());
    }
    bool main_ok = false;
    if (init_ok) {
        const HostGapScope scope("prep.main");
        main_ok = execute_prepared_command_list_serial(context, commands.commands, "main", commands.commands.size());
    }
    if (!init_ok || !main_ok) {
        return false;
    }
    // Registered host inputs can be overwritten as soon as graph_compute returns; finish their queued reads first.
    Status flush_status = flush_stream_commands(context, "flush direct HRX command program");
    if (!flush_status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(flush_status));
        return false;
    }
    Status wait_status = wait_stream_commands(context, "wait for direct HRX command program", &commands);
    if (!wait_status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(wait_status));
        return false;
    }
    mark_graph_replay_synchronized(context);
    HRX_DEBUG_SERIAL_SYNC(debug, "host-staging-download-pre");
    Status download_status;
    {
        const HostGapScope scope("prep.download");
        download_status = download_prepared_host_staging(context, commands);
    }
    if (!download_status.success()) {
        GGML_LOG_ERROR("%s: %s\n", __func__, status_first_error(download_status));
        return false;
    }
    HRX_DEBUG_SERIAL_SYNC(debug, "host-staging-download-post");
    // Uploads from registered host buffers are device-timeline copies that read
    // the host memory when they execute. ggml writes the next graph's inputs
    // into that same memory as soon as graph_compute returns, so wait for this
    // program here, as the graph replay path does after its launch.
    bool reads_registered_host_memory = false;
    for (const HostStagingBuffer & staging : commands.host_staging) {
        reads_registered_host_memory =
            reads_registered_host_memory || (staging.upload && staging.source_host_buffer.valid());
    }
    if (reads_registered_host_memory) {
        static thread_local WaitHistory registered_upload_wait_history;
        const HostGapScope                 scope("prep.sync");  // the device wait the replay path takes in replay.wait
        if (ErrorResult error =
                take_status(stream_synchronize_sleeping(context.stream, registered_upload_wait_history))) {
            GGML_LOG_ERROR("%s: wait for HRX command program reading host memory: %s\n", __func__, error->c_str());
            return false;
        }
        mark_graph_replay_synchronized(context);
    }
    return true;
}

bool execute_command_program(const CommandProgramExecutionContext & context,
                             const CommandProgram &                 commands,
                             const CommandProgramBindings &         bindings) {
    // engine #572: the direct (uncached) entry, the fourth prepare_command_program call site. Without this scope the
    // uncached path pays the same per-shape preparation as the cache-miss paths and reports it as graph.execute.
    PreparedCommandProgram prepared = [&] {
        const HostGapScope scope("prep.prepare");
        return prepare_command_program(context, commands, bindings);
    }();
    return bind_and_execute_prepared_command_program(context, commands, bindings, prepared);
}

}  // namespace ggml::hrx

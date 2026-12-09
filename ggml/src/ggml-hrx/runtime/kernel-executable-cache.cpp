#include "kernel-executable-cache.h"

#include "ggml-impl.h"
#include "hrx-interop-utils.h"
#include "hip/hip-kernel-loader.h"
#include "hip/hip-kernel-registry.h"

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

namespace ggml::hrx {
namespace {

// The cache key is a kernel name plus its configuration, and a compiled-ABI mismatch names the kernel too: both
// describe the private kernel set, so a default run names the class and GGML_HRX_REPORT=1 names the detail.
static const char * disclosed(const char * detail) {
    return ggml::hrx::Status::detail_reported() ? detail : "<withheld: GGML_HRX_REPORT=1>";
}
static const char * disclosed(const std::string & detail) {
    return disclosed(detail.c_str());
}

// hrx-system reports a code publication that outlived its budget as DEADLINE_EXCEEDED from the publication
// wait (code_queue.c, "wait for compute code publication"). The publication is still in flight and the compiled
// kernel is good, so this is a slow publication rather than a broken kernel: retrying the load drains the
// straggling publication under a fresh budget instead of failing the dispatch (engine#3916).
static bool is_publication_timeout(const std::string & error_message) {
    return error_message.find("wait for compute code publication") != std::string::npos &&
           error_message.find("DEADLINE_EXCEEDED") != std::string::npos;
}

// One retry: a straggling publication on top of a second one is a publication problem, not a kernel problem.
static constexpr int kPublicationTimeoutRetries = 1;

static ggml_hrx_loom_jit_source_format to_jit_source_format(KernelSourceFormat format) {
    switch (format) {
        case KERNEL_SOURCE_FORMAT_TEXT:
            return GGML_HRX_LOOM_JIT_SOURCE_FORMAT_TEXT;
        case KERNEL_SOURCE_FORMAT_BINARY:
            return GGML_HRX_LOOM_JIT_SOURCE_FORMAT_BYTECODE;
    }
    return GGML_HRX_LOOM_JIT_SOURCE_FORMAT_TEXT;
}

static void append_u32(std::vector<uint8_t> & bytes, uint32_t value) {
    const size_t offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

static bool pack_kernel_constants(const KernelDefinition & definition,
                                  const Dispatch &         dispatch,
                                  std::vector<uint8_t> &   constants) {
    constants.clear();
    for (const KernelScalarDefinition & parameter : definition.launch_parameters) {
        const char * name = parameter.name != nullptr ? parameter.name : "";
        const char * type = parameter.type != nullptr ? parameter.type : "";
        const auto   item = dispatch.kernel.integer_parameters.find(name);
        if (item == dispatch.kernel.integer_parameters.end() || std::strcmp(type, "index") != 0 || item->second < 0 ||
            static_cast<uint64_t>(item->second) > std::numeric_limits<uint32_t>::max()) {
            constants.clear();
            GGML_LOG_ERROR("%s: invalid launch scalar %s for %s\n", __func__, disclosed(name),
                           disclosed(kernel_definition_name(definition)));
            return false;
        }
        append_u32(constants, static_cast<uint32_t>(item->second));
    }
    return true;
}

static std::string kernel_executable_key(const KernelDefinition & definition,
                                         const Dispatch &         dispatch,
                                         const char *             target) {
    std::ostringstream out;
    out << (target != nullptr ? target : "") << '|' << definition.source_digest << '|' << definition.symbol
        << "|recipe=" << definition.compile_recipe.mode << "|workload="
        << (dispatch.kernel.workload_specialization == WorkloadSpecialization::Dynamic ? "dynamic" : "exact");
    if (dispatch.kernel.workload_specialization == WorkloadSpecialization::Exact) {
        for (const KernelScalarDefinition & parameter : definition.workload_parameters) {
            const char * name = parameter.name != nullptr ? parameter.name : "";
            const auto   item = dispatch.kernel.integer_parameters.find(name);
            out << '|' << name << '=';
            if (item == dispatch.kernel.integer_parameters.end()) {
                out << "<missing>";
            } else {
                out << item->second;
            }
        }
    }
    for (const KernelCompileConfig & config : definition.compile_config) {
        out << '|' << (config.key != nullptr ? config.key : "") << '=' << (config.value != nullptr ? config.value : "");
    }
    for (const auto & config : dispatch.kernel.compile_parameters) {
        out << '|' << config.first << '=' << config.second;
    }
    return out.str();
}

static bool build_compile_request(const KernelDefinition &   definition,
                                  const Dispatch &           dispatch,
                                  LoomKernelCompileRequest & request) {
    if (definition.compile_recipe.primary_sources.empty()) {
        GGML_LOG_ERROR("%s: kernel %s has no primary source\n", __func__, disclosed(kernel_definition_name(definition)));
        return false;
    }
    const KernelSourceRef & primary_source = definition.compile_recipe.primary_sources.front();
    const KernelSource *    source         = primary_source.contents;
    if (source == nullptr) {
        GGML_LOG_ERROR("%s: missing embedded source for %s\n", __func__, disclosed(primary_source.path));
        return false;
    }

    request.source_data          = source->source.data;
    request.source_size          = source->source.length;
    request.source_format        = to_jit_source_format(source->source.format);
    request.source_identifier    = primary_source.path != nullptr ? primary_source.path : "";
    request.symbol               = definition.symbol != nullptr ? definition.symbol : "";
    request.launch_config_symbol = definition.name != nullptr ? definition.name : "";

    request.dependencies.reserve(definition.compile_recipe.library_sources.size());
    for (const KernelSourceRef & dependency_ref : definition.compile_recipe.library_sources) {
        const KernelSource * dependency = dependency_ref.contents;
        if (dependency == nullptr) {
            GGML_LOG_ERROR("%s: missing embedded dependency for %s\n", __func__, disclosed(dependency_ref.path));
            return false;
        }
        request.dependencies.push_back({
            dependency->source.data,
            dependency->source.length,
            to_jit_source_format(dependency->source.format),
            dependency_ref.path,
        });
    }

    std::map<std::string, std::string> merged_configs;
    for (const KernelCompileConfig & config : definition.compile_config) {
        merged_configs[config.key != nullptr ? config.key : ""] = config.value != nullptr ? config.value : "";
    }
    for (const auto & config : dispatch.kernel.compile_parameters) {
        merged_configs[config.first] = config.second;
    }
    request.config_storage.reserve(merged_configs.size());
    for (const auto & config : merged_configs) {
        request.config_storage.push_back(config);
    }

    request.workload.reserve(definition.workload_parameters.size());
    for (const KernelScalarDefinition & parameter : definition.workload_parameters) {
        const char * name = parameter.name != nullptr ? parameter.name : "";
        const char * type = parameter.type != nullptr ? parameter.type : "";
        const auto   item = dispatch.kernel.integer_parameters.find(name);
        if (item == dispatch.kernel.integer_parameters.end() || std::strcmp(type, "index") != 0) {
            GGML_LOG_ERROR("%s: invalid workload scalar %s for %s\n", __func__, disclosed(name),
                           kernel_definition_name(definition).c_str());
            return false;
        }
        request.workload.push_back(item->second);
    }
    request.specialize_workload = dispatch.kernel.workload_specialization == WorkloadSpecialization::Exact;
    return true;
}

static std::shared_ptr<KernelExecutable> load_kernel_executable(const KernelExecutablePrepareContext & context,
                                                                const KernelDefinition &               definition,
                                                                const Dispatch &                       dispatch,
                                                                const std::vector<uint8_t> &           constants,
                                                                const std::string &                    key,
                                                                ggml_hrx_loom_jit_compile_result &     compiled,
                                                                std::string &                          error_message) {
    if (context.device == nullptr) {
        error_message = "missing HRX device";
        GGML_LOG_ERROR("%s: load %s: %s\n", __func__, disclosed(key), disclosed(error_message));
        return nullptr;
    }
    if (context.target == nullptr) {
        error_message = "missing HRX target";
        GGML_LOG_ERROR("%s: load %s: %s\n", __func__, disclosed(key), disclosed(error_message));
        return nullptr;
    }

    auto executable    = std::make_shared<KernelExecutable>();
    executable->launch = compiled.launch_config;
    if (dispatch.kernel.workload_specialization == WorkloadSpecialization::Dynamic) {
        executable->launch_program = std::exchange(compiled.launch_program, nullptr);
        executable->workload_parameter_names.reserve(definition.workload_parameters.size());
        for (const KernelScalarDefinition & parameter : definition.workload_parameters) {
            executable->workload_parameter_names.emplace_back(parameter.name != nullptr ? parameter.name : "");
        }
    }
    for (int attempt = 0;; ++attempt) {
        ErrorResult error = take_status(hrx_executable_load_data(context.device, compiled.hsaco_data,
                                                                 compiled.hsaco_size, "amdgpu", context.target,
                                                                 &executable->executable));
        if (!error) {
            break;
        }
        if (attempt >= kPublicationTimeoutRetries || !is_publication_timeout(*error)) {
            error_message = "load " + key + ": " + *error;
            GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
            return nullptr;
        }
        GGML_LOG_WARN("%s: load %s: %s; retrying the publication\n", __func__, disclosed(key), disclosed(*error));
    }
    if (ErrorResult error = take_status(hrx_executable_lookup_export_by_name(executable->executable, definition.name,
                                                                             &executable->export_ordinal))) {
        error_message = "lookup " + key + ": " + *error;
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
        return nullptr;
    }
    if (ErrorResult error = take_status(
            hrx_executable_export_info(executable->executable, executable->export_ordinal, &executable->export_info))) {
        error_message = "inspect " + key + ": " + *error;
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
        return nullptr;
    }
    if (executable->export_info.binding_count != dispatch.bindings.size() ||
        executable->export_info.constant_byte_length != constants.size() ||
        executable->export_info.parameter_count != dispatch.bindings.size() + definition.launch_parameters.size()) {
        error_message = "compiled ABI does not match manifest for " + key;
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
        return nullptr;
    }
    if (executable->launch_program == nullptr &&
        (executable->launch.workgroup_count[0] == 0 || executable->launch.workgroup_size[0] == 0)) {
        error_message = "compiled launch geometry is empty for " + key;
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
        return nullptr;
    }
    return executable;
}

}  // namespace

class KernelExecutableCacheEntry {
  public:
    KernelExecutableCacheEntry(std::string              key,
                               const KernelDefinition & definition,
                               const Dispatch &         dispatch,
                               LoomCompiledKernelRef    compiled_ref) :
        key(std::move(key)),
        definition(&definition),
        dispatch(dispatch),
        compiled_ref(std::move(compiled_ref)) {}

    std::mutex                        mutex;
    std::condition_variable           complete;
    std::string                       key;
    const KernelDefinition *          definition = nullptr;
    Dispatch                          dispatch;
    LoomCompiledKernelRef             compiled_ref;
    std::atomic<std::shared_ptr<KernelExecutable>> executable;
    std::string                       error;

    enum class LoadState {
        Unloaded,
        Loading,
        Loaded,
        Failed,
    };

    std::atomic<LoadState> load_state = LoadState::Unloaded;
};

KernelExecutable::~KernelExecutable() {
    ggml_hrx_loom_jit_launch_program_release(launch_program);
    if (executable != nullptr) {
        hrx_executable_release(executable);
    }
}

KernelExecutableCache::KernelExecutableCache(LoomJitMode mode) : mode_(mode), mode_is_forced_(true) {}

KernelExecutableCache::~KernelExecutableCache() {
    clear();
}

bool KernelExecutableCache::ensure_jit_locked(const char * target, std::string & error_message) {
    if (target == nullptr || target[0] == '\0') {
        error_message = "missing HRX target";
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
        return false;
    }
    if (jit_ != nullptr) {
        if (target_ != target) {
            error_message =
                "HRX kernel executable cache target mismatch: existing " + target_ + ", requested " + target;
            GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));
            return false;
        }
        return true;
    }

    jit_ = mode_is_forced_ ? create_loom_jit(target, mode_, error_message) : create_loom_jit(target, error_message);
    if (jit_ == nullptr) {
        if (error_message.empty()) {
            error_message = "create Loom JIT failed";
        }
        return false;
    }
    target_ = target;
    return true;
}

KernelExecutableRef KernelExecutableCache::get_or_compile(const KernelExecutablePrepareContext & context,
                                                          const KernelDefinition &               definition,
                                                          const Dispatch &                       dispatch,
                                                          std::vector<uint8_t> &                 constants) {
    KernelExecutableRef ref;
    if (!pack_kernel_constants(definition, dispatch, constants)) {
        return ref;
    }

    const std::string        key = kernel_executable_key(definition, dispatch, context.target);
    LoomKernelCompileRequest request;
    LoomCompiledKernelRef    compiled_ref;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto                  found = cache_.find(key);
        if (found != cache_.end()) {
            ref.entry = found->second;
            return ref;
        }
        if (is_hip_kernel_definition(definition)) {
            auto entry = std::make_shared<KernelExecutableCacheEntry>(
                key, definition, dispatch, make_hip_compiled_kernel(key, definition, dispatch, context.target));
            cache_.emplace(key, entry);
            ref.entry = std::move(entry);
            return ref;
        }
        std::string error_message;
        if (!ensure_jit_locked(context.target, error_message)) {
            return ref;
        }
        if (!build_compile_request(definition, dispatch, request)) {
            return ref;
        }

        if (trace_id_ != 0) {
            request.trace = { trace_id_, 0, compile_trace_next_id() };
            if (context.trace != nullptr) {
                request.trace.execution_id = context.trace->ids.execution_id;
                ++context.trace->compilations;
            }
            trace_compile_request(key, definition, dispatch, request);
        }
        compiled_ref = jit_->compile(key, std::move(request));
        auto entry   = std::make_shared<KernelExecutableCacheEntry>(key, definition, dispatch, compiled_ref);
        cache_.emplace(key, entry);
        ref.entry = std::move(entry);
    }
    return ref;
}

std::shared_ptr<KernelExecutable> KernelExecutableCache::materialize(const KernelExecutablePrepareContext & context,
                                                                     const KernelExecutableRef &            ref,
                                                                     const std::vector<uint8_t> &           constants) {
    if (!ref.valid()) {
        return nullptr;
    }

    KernelExecutableCacheEntry &          entry      = *ref.entry;
    KernelExecutableCacheEntry::LoadState load_state = entry.load_state.load(std::memory_order_acquire);
    if (load_state == KernelExecutableCacheEntry::LoadState::Loaded) {
        return entry.executable.load(std::memory_order_acquire);
    }
    if (load_state == KernelExecutableCacheEntry::LoadState::Failed) {
        std::lock_guard<std::mutex> entry_lock(entry.mutex);
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(entry.error));
        return nullptr;
    }

    KernelExecutableCacheEntry::LoadState expected = KernelExecutableCacheEntry::LoadState::Unloaded;
    if (!entry.load_state.compare_exchange_strong(expected, KernelExecutableCacheEntry::LoadState::Loading,
                                                  std::memory_order_acq_rel, std::memory_order_acquire)) {
        std::unique_lock<std::mutex> entry_lock(entry.mutex);
        entry.complete.wait(entry_lock, [&] {
            const KernelExecutableCacheEntry::LoadState current = entry.load_state.load(std::memory_order_acquire);
            return current == KernelExecutableCacheEntry::LoadState::Loaded ||
                   current == KernelExecutableCacheEntry::LoadState::Failed;
        });
        if (entry.load_state.load(std::memory_order_acquire) == KernelExecutableCacheEntry::LoadState::Failed) {
            GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(entry.error));
            return nullptr;
        }
        return entry.executable.load(std::memory_order_acquire);
    }

    LoomCompiledKernelRef compiled_ref;
    {
        std::lock_guard<std::mutex> entry_lock(entry.mutex);
        compiled_ref = entry.compiled_ref;
    }

    std::string error_message;
    const uint64_t waiting_execution_id = context.trace != nullptr ? context.trace->ids.execution_id : 0;
    const bool has_compilation = compiled_ref != nullptr;
    const bool compilation_succeeded = has_compilation ? compiled_ref->resolve(waiting_execution_id) : false;
    if (!compilation_succeeded) {
        error_message = compiled_ref ? compiled_ref->error_message() : "missing compiled kernel";
        GGML_LOG_ERROR("%s: %s\n", __func__, disclosed(error_message));

        {
            std::lock_guard<std::mutex> entry_lock(entry.mutex);
            entry.error = error_message;
            entry.load_state.store(KernelExecutableCacheEntry::LoadState::Failed, std::memory_order_release);
        }
        entry.complete.notify_all();

        std::lock_guard<std::mutex> lock(mutex_);
        const auto                  found = cache_.find(entry.key);
        if (found != cache_.end() && found->second == ref.entry) {
            cache_.erase(found);
        }
        return nullptr;
    }

    ggml_hrx_loom_jit_compile_result  compiled   = compiled_ref->take_result();
    std::shared_ptr<KernelExecutable> executable = load_kernel_executable(
        context, *entry.definition, entry.dispatch, constants, entry.key, compiled, error_message);

    if (executable != nullptr) {
        compiled.reset();
        {
            std::lock_guard<std::mutex> entry_lock(entry.mutex);
            entry.compiled_ref.reset();
            entry.executable.store(executable, std::memory_order_release);
            entry.load_state.store(KernelExecutableCacheEntry::LoadState::Loaded, std::memory_order_release);
        }
    } else {
        {
            std::lock_guard<std::mutex> entry_lock(entry.mutex);
            entry.error = std::move(error_message);
            entry.load_state.store(KernelExecutableCacheEntry::LoadState::Failed, std::memory_order_release);
        }
    }
    entry.complete.notify_all();

    if (executable == nullptr) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto                  found = cache_.find(entry.key);
        if (found != cache_.end() && found->second == ref.entry) {
            cache_.erase(found);
        }
    }
    return executable;
}

std::shared_ptr<KernelExecutable> KernelExecutableCache::prepare(const KernelExecutablePrepareContext & context,
                                                                 const KernelDefinition &               definition,
                                                                 const Dispatch &                       dispatch,
                                                                 std::vector<uint8_t> &                 constants) {
    const KernelExecutableRef ref = get_or_compile(context, definition, dispatch, constants);
    return materialize(context, ref, constants);
}

void KernelExecutableCache::clear() {
    if (jit_ != nullptr) {
        jit_->clear();
    }
    std::lock_guard<std::mutex> lock(mutex_);
    cache_.clear();
    jit_.reset();
    target_.clear();
    if (trace_id_ != 0) {
        trace_compile_cache_clear(trace_id_);
        trace_id_ = compile_trace_next_id();
    }
}

}  // namespace ggml::hrx

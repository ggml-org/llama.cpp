#pragma once

#include "dispatch/dispatch.h"
#include "hrx_runtime.h"
#include "hrx-api-compat.h"
#include "kernel-corpus/kernel-corpus.h"
#include "runtime/loom-kernel-jit.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ggml::hrx {

class KernelExecutableCacheEntry;

struct KernelExecutable {
    ~KernelExecutable();

    hrx_executable_t                  executable     = nullptr;
    uint32_t                          export_ordinal = 0;
    hrx_executable_export_info_t      export_info    = {};
    ggml_hrx_loom_jit_launch_config   launch;
    // A dynamic workload keeps the compiled launch program and evaluates it for each dispatch's workload values.
    ggml_hrx_loom_jit_launch_program * launch_program = nullptr;
    std::vector<std::string>          workload_parameter_names;
};

struct KernelExecutablePrepareContext {
    hrx_device_t device = nullptr;
    const char * target = nullptr;
    CompileTraceExecution * trace = nullptr;
};

struct KernelExecutableRef {
    std::shared_ptr<KernelExecutableCacheEntry> entry;

    bool valid() const { return entry != nullptr; }
};

class KernelExecutableCache {
  public:
    KernelExecutableCache() = default;
    explicit KernelExecutableCache(LoomJitMode mode);
    ~KernelExecutableCache();

    KernelExecutableRef get_or_compile(const KernelExecutablePrepareContext & context,
                                       const KernelDefinition &               definition,
                                       const Dispatch &                       dispatch,
                                       std::vector<uint8_t> &                 constants);

    std::shared_ptr<KernelExecutable> materialize(const KernelExecutablePrepareContext & context,
                                                  const KernelExecutableRef &            ref,
                                                  const std::vector<uint8_t> &           constants);

    std::shared_ptr<KernelExecutable> prepare(const KernelExecutablePrepareContext & context,
                                              const KernelDefinition &               definition,
                                              const Dispatch &                       dispatch,
                                              std::vector<uint8_t> &                 constants);

    void clear();

    uint64_t trace_id() const { return trace_id_; }

  private:
    bool ensure_jit_locked(const char * target, std::string & error_message);

    std::mutex                                                                   mutex_;
    std::unordered_map<std::string, std::shared_ptr<KernelExecutableCacheEntry>> cache_;
    std::unique_ptr<LoomJit>                                                     jit_;
    std::string                                                                  target_;
    LoomJitMode                                                                  mode_           = LoomJitMode::Async;
    bool                                                                         mode_is_forced_ = false;
    uint64_t trace_id_ = compile_trace_enabled() ? compile_trace_next_id() : 0;
};

}  // namespace ggml::hrx

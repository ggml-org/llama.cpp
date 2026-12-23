#pragma once

// Phase 8 M2: MoE placement planner on top of --fit.
//
// Advisory by default: it probes the machine and the model, computes a plan
// with a human-readable reason per decision, and persists it under
// <runtime data>/fit-plans/<plan_key>.json. It never edits a preset.
// --fit-apply applies the plan's device cache size and host-expert placement
// for one run only.

#include "common.h"
#include "llama.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// policy constants mirrored from the Phase 3 RAM guard and the --fit margin
constexpr uint64_t COMMON_MOE_FIT_RAM_CEILING_BYTES  = 14ull*1024*1024*1024;
constexpr uint64_t COMMON_MOE_FIT_RAM_FLOOR_BYTES    = 2ull*1024*1024*1024;
constexpr uint64_t COMMON_MOE_FIT_RAM_HEADROOM_BYTES = 2ull*1024*1024*1024;
constexpr uint64_t COMMON_MOE_FIT_VRAM_MARGIN_BYTES  = 1ull*1024*1024*1024;

struct common_moe_fit_volume {
    std::string path;        // "D:"
    std::string drive_class; // fixed/removable/network + measured class
    double      read_mib_s = 0.0;
};

struct common_moe_fit_model_facts {
    std::string path;
    std::string sha256;
    std::string architecture;
    std::string quant;
    uint32_t    n_layer       = 0;
    uint32_t    n_expert      = 0;
    uint32_t    n_expert_used = 0;
    uint32_t    n_embd        = 0;
    uint32_t    n_ff_exp      = 0;
    uint64_t    file_bytes    = 0;
    uint64_t    expert_bytes  = 0;
    uint64_t    expert_tensors = 0;
    bool        hybrid        = false;
    // attention shape, for the KV estimate
    uint32_t    n_head        = 0;
    uint32_t    n_head_kv     = 0;
    uint32_t    n_embd_head_k = 0;
    uint32_t    n_embd_head_v = 0;
    uint32_t    n_attn_full_layers = 0; // layers with full-context KV
    uint32_t    n_attn_swa_layers  = 0; // layers with sliding-window KV
    uint32_t    n_swa_tokens      = 0; // sliding window size
    bool        mla           = false;  // compressed latent KV (kv_lora_rank)
};

struct common_moe_fit_machine_facts {
    std::string gpu_name;
    std::string gpu_description;
    std::string gpu_driver; // best effort, "unavailable" when not queryable
    uint64_t    gpu_total_bytes     = 0;
    uint64_t    gpu_free_bytes      = 0;
    uint64_t    ram_total_bytes     = 0;
    uint64_t    ram_available_bytes = 0;
    uint64_t    commit_total_bytes  = 0;
    uint64_t    commit_limit_bytes  = 0;
    uint32_t    cpu_threads        = 0;
    std::string cpu_model;
    std::string cpu_isa;
    std::vector<common_moe_fit_volume> volumes;
    std::string hardware_fingerprint;
};

struct common_moe_fit_plan {
    int         schema = 1;
    std::string hardware_fingerprint;
    std::string model_sha256;
    std::string quant;
    uint32_t    context   = 0;
    std::string plan_key;
    uint64_t    created_unix = 0;

    // machine state at planning time (free VRAM is an invalidation key)
    uint64_t    gpu_free_bytes     = 0;
    uint64_t    gpu_total_bytes    = 0;
    uint64_t    ram_available_bytes = 0;
    uint64_t    ram_total_bytes    = 0;
    uint64_t    ram_budget_bytes   = 0;

    // model
    std::string architecture;
    uint64_t    file_bytes        = 0;
    uint64_t    expert_bytes      = 0;
    uint64_t    non_expert_bytes  = 0;
    uint64_t    per_expert_bytes  = 0;
    uint64_t    per_layer_expert_bytes = 0;
    uint32_t    n_layer           = 0;
    uint32_t    n_expert          = 0;
    uint32_t    n_expert_used     = 0;

    // decision
    uint64_t    kv_vram_bytes      = 0;
    uint64_t    weights_vram_bytes = 0;
    int64_t     vram_surplus_bytes = 0;
    uint32_t    recommended_moe_cache_mib = 0;
    uint32_t    recommended_n_cpu_moe     = 0;
    uint64_t    host_expert_bytes  = 0;
    uint64_t    stream_expert_bytes = 0;
    uint64_t    page_cache_bound_bytes = 0; // bound on page-cache growth from streamed reads
    bool        fallback_cpu_expert = false; // the guard refused the streaming bound; use CPU experts
    bool        fits_vram          = false;
    bool        fits_vram_ram      = false;
    bool        needs_streaming    = false;
    bool        guard_agrees       = false;
    bool        guard_checked      = false;
    std::string guard_reason;

    std::vector<std::string> reasons;
};

// Reads the expert facts from the GGUF header (no weights are loaded) and the
// SHA-256 of the file. The SHA-256 is cached under cache_dir keyed by
// path+size+mtime, so an unchanged file is not rehashed.
common_moe_fit_model_facts common_moe_fit_probe_model(const std::string & path, const std::string & cache_dir);

// Probes the machine the process runs on. model_path selects the volume that
// is read-calibrated for the disk profile.
common_moe_fit_machine_facts common_moe_fit_probe_machine(const std::string & model_path);

// Pure planner: no I/O, no allocation beyond the plan itself.
common_moe_fit_plan common_moe_fit_make_plan(
        const common_moe_fit_machine_facts & machine,
        const common_moe_fit_model_facts & model,
        uint32_t context);

bool common_moe_fit_store(const std::string & dir, const common_moe_fit_plan & plan, std::string * error);
// Reuses a stored plan only when the fingerprint, model, quant and context
// match and free VRAM has not dropped below the value the plan was made with.
bool common_moe_fit_load(const std::string & dir, const std::string & plan_key,
        const common_moe_fit_machine_facts & machine, common_moe_fit_plan & plan, std::string * error);

// Runs the planner for this process: probe, reuse or replan, persist, and apply
// the plan when --fit-apply is set. Called from common_init_from_params.
void common_moe_fit_run(common_params & params, llama_model_params & mparams, llama_context_params & cparams);

// Applies a plan to the in-memory run parameters only (never to a preset):
// the device MoE cache size and the host-expert tensor overrides. Returns the
// number of host expert layers actually applied; 0 when nothing was applied
// or the override array has no room. `mparams.tensor_buft_overrides` is
// re-pointed at the updated array.
uint32_t common_moe_fit_apply(const common_moe_fit_plan & plan, common_params & params,
        llama_model_params & mparams, llama_context_params & cparams);

// The plan produced by the last common_moe_fit_run call, if any.
const std::optional<common_moe_fit_plan> & common_moe_fit_last_plan();

// Records the RAM guard admission check for the last plan and rewrites the
// persisted JSON (called by the server after the context exists).
void common_moe_fit_record_guard(const std::string & dir, bool admitted, const std::string & reason,
        bool fallback_cpu_expert = false);

// RAM the planner may use for host-resident experts: the guard's runtime
// allowance minus the 2 GiB headroom for other processes.
uint64_t common_moe_fit_ram_budget(uint64_t ram_available_bytes);

// The last plan as JSON ({"enabled": false} when the planner did not run).
std::string common_moe_fit_last_plan_json();

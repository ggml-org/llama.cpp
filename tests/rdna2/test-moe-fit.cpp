// Phase 8 M2: the MoE placement planner's pure math, persistence and
// invalidation. No model file and no GPU are required.

#include "moe-fit.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr uint64_t MiB = 1024ull*1024ull;
constexpr uint64_t GiB = 1024ull*MiB;

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

common_moe_fit_machine_facts machine(uint64_t free_vram, uint64_t avail_ram) {
    common_moe_fit_machine_facts m;
    m.gpu_name            = "synthetic GPU";
    m.gpu_total_bytes     = 16*GiB;
    m.gpu_free_bytes      = free_vram;
    m.ram_total_bytes     = 32*GiB;
    m.ram_available_bytes = avail_ram;
    m.cpu_threads         = 8;
    m.cpu_model           = "synthetic CPU";
    m.cpu_isa             = "avx2";
    m.volumes.push_back({"D:", "fixed+ssd-like", 2000.0});
    m.hardware_fingerprint = "synthetic-fingerprint";
    return m;
}

common_moe_fit_model_facts model(uint64_t expert_bytes) {
    common_moe_fit_model_facts f;
    f.path            = "synthetic.gguf";
    f.sha256          = "synthetic-sha";
    f.architecture    = "syntheticmoe";
    f.quant           = "ftype_7";
    f.n_layer         = 24;
    f.n_expert        = 128;
    f.n_expert_used   = 8;
    f.n_embd          = 4096;
    f.n_ff_exp        = 1024;
    f.file_bytes      = expert_bytes + 1*GiB;
    f.expert_bytes    = expert_bytes;
    f.expert_tensors  = 72;
    return f;
}

} // namespace

int main() {
    try {
        // RAM budget: min(14 GiB ceiling, Available - 2 GiB floor) - 2 GiB headroom
        require(common_moe_fit_ram_budget(20*GiB) == 12*GiB, "20 GiB available must plan 12 GiB");
        require(common_moe_fit_ram_budget(16*GiB) == 12*GiB, "16 GiB available must plan 12 GiB");
        require(common_moe_fit_ram_budget(4*GiB)  == 0,      "4 GiB available must plan 0");
        require(common_moe_fit_ram_budget(1*GiB)  == 0,      "1 GiB available must plan 0");

        // all experts fit in VRAM: no host set and no cache
        {
            const auto m = machine(16*GiB, 20*GiB);
            const auto f = model(7*GiB);
            const auto p = common_moe_fit_make_plan(m, f, 8192);
            require(p.fits_vram, "7 GiB of experts must fit 16 GiB of free VRAM");
            require(p.host_expert_bytes == 0, "no host experts when all fit");
            require(p.recommended_moe_cache_mib == 0, "no cache when all experts are resident");
            require(p.recommended_n_cpu_moe == 0, "no host layers when all fit");
            require(p.fits_vram_ram, "a fully resident plan fits");
            require(!p.needs_streaming, "a fully resident plan does not stream");
            require(!p.reasons.empty(), "every plan carries reasons");
            require(p.plan_key.size() == 64, "plan key is a sha256 hex string");
        }

        // tight VRAM: experts spill to the host and a cache is reserved
        {
            const auto m = machine(4*GiB, 20*GiB);
            const auto f = model(7*GiB);
            const auto p = common_moe_fit_make_plan(m, f, 8192);
            require(!p.fits_vram, "7 GiB of experts cannot fit 4 GiB of free VRAM");
            require(p.host_expert_bytes > 0, "the host keeps the experts that do not fit");
            require(p.recommended_n_cpu_moe > 0, "some layers must be host-resident");
            require(p.recommended_moe_cache_mib > 0, "a cache is reserved while experts are host-resident");
            require(p.recommended_moe_cache_mib % 64 == 0, "the cache is rounded to 64 MiB");
            require(p.fits_vram_ram, "7 GiB of host experts fit the 12 GiB RAM budget");
            require(!p.needs_streaming, "no streaming while the host set fits RAM");
        }

        // host experts beyond the RAM budget need the streaming tier
        {
            const auto m = machine(4*GiB, 8*GiB);
            const auto f = model(30*GiB);
            const auto p = common_moe_fit_make_plan(m, f, 8192);
            require(!p.fits_vram, "30 GiB of experts cannot be resident");
            require(!p.fits_vram_ram, "30 GiB of host experts exceed the RAM budget");
            require(p.needs_streaming, "a plan beyond VRAM+RAM needs streaming");
            require(p.stream_expert_bytes == p.host_expert_bytes - p.ram_budget_bytes,
                    "streamed bytes are the host set over the RAM budget");
            require(p.page_cache_bound_bytes > 0 &&
                    p.page_cache_bound_bytes <= p.stream_expert_bytes,
                    "a streaming plan bounds the page cache within the streamed set");
        }

        // dense model: no expert decision
        {
            const auto m = machine(16*GiB, 20*GiB);
            auto f = model(0);
            f.n_expert = 0;
            const auto p = common_moe_fit_make_plan(m, f, 4096);
            require(p.fits_vram, "a dense model fits when VRAM is free");
            require(p.host_expert_bytes == 0 && p.recommended_moe_cache_mib == 0,
                    "a dense model has no expert placement");
        }

        // plan key stability and context sensitivity
        {
            const auto m = machine(8*GiB, 20*GiB);
            const auto f = model(7*GiB);
            const auto a = common_moe_fit_make_plan(m, f, 8192);
            const auto b = common_moe_fit_make_plan(m, f, 8192);
            const auto c = common_moe_fit_make_plan(m, f, 16384);
            require(a.plan_key == b.plan_key, "the same inputs must produce the same plan key");
            require(a.plan_key != c.plan_key, "a different context must produce a different plan key");

            // store / load round trip and invalidation on a free-VRAM drop
            const auto dir = std::filesystem::temp_directory_path() / "rdna2-moe-fit-test";
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
            std::string error;
            require(common_moe_fit_store(dir.u8string(), a, &error), "plan store failed: " + error);
            common_moe_fit_plan loaded;
            require(common_moe_fit_load(dir.u8string(), a.plan_key, m, loaded, &error),
                    "stored plan did not load: " + error);
            require(loaded.plan_key == a.plan_key, "loaded plan key changed");
            auto m2 = m;
            m2.gpu_free_bytes = m.gpu_free_bytes - 1*GiB;
            require(!common_moe_fit_load(dir.u8string(), a.plan_key, m2, loaded, &error),
                    "a plan must be invalidated when free VRAM drops");
            auto m3 = m;
            m3.hardware_fingerprint = "another-machine";
            require(!common_moe_fit_load(dir.u8string(), a.plan_key, m3, loaded, &error),
                    "a plan must be invalidated when the hardware fingerprint changes");
            std::filesystem::remove_all(dir, ec);
        }

        // --fit-apply applies the full plan for one run: cache size and the
        // host-expert tensor overrides, without touching a preset file.
        {
            common_moe_fit_plan p;
            p.recommended_moe_cache_mib = 2048;
            p.recommended_n_cpu_moe     = 4;

            common_params params;
            // a pre-existing override (e.g. -cmoe) plus the terminator padding
            // that the argument parser reserves
            params.tensor_buft_overrides.push_back({ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
            params.tensor_buft_overrides.push_back({ nullptr, nullptr });
            params.tensor_buft_overrides.push_back({ nullptr, nullptr });

            llama_model_params mparams = llama_model_default_params();
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
            llama_context_params cparams = llama_context_default_params();

            const uint32_t applied = common_moe_fit_apply(p, params, mparams, cparams);
            require(applied == 4, "all four host expert layers must be applied");
            require(params.moe_cache_size == 2048*MiB, "the plan cache size must be applied to the params");
            require(cparams.moe_cache_size == 2048*MiB, "the plan cache size must reach the context params");
            require(mparams.tensor_buft_overrides == params.tensor_buft_overrides.data(),
                    "the model params must point at the updated override array");
            require(params.tensor_buft_overrides[0].pattern != nullptr &&
                    std::string(params.tensor_buft_overrides[0].pattern).find("ffn") != std::string::npos,
                    "the existing override must be preserved");
            for (int i = 0; i < 4; ++i) {
                const auto & o = params.tensor_buft_overrides[1 + i];
                require(o.pattern != nullptr, "a host expert override is missing its pattern");
                require(std::string(o.pattern) == "blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps",
                        "a host expert override has the wrong layer pattern");
                require(o.buft == ggml_backend_cpu_buffer_type(), "a host expert override is not on the CPU");
            }
            require(params.tensor_buft_overrides[5].pattern == nullptr,
                    "the override array must stay terminated");

            // the guard fallback disables the cache and keeps every expert on the CPU
            common_moe_fit_plan fallback = p;
            fallback.fallback_cpu_expert = true;
            common_params params2;
            llama_model_params mparams2 = llama_model_default_params();
            llama_context_params cparams2 = llama_context_default_params();
            require(common_moe_fit_apply(fallback, params2, mparams2, cparams2) == 0,
                    "a CPU-expert fallback adds no per-layer overrides");
            require(cparams2.moe_cache_size == 0, "a CPU-expert fallback reserves no device cache");

            // a plan that needs no host experts applies no cache: the cache is
            // gated on host expert placement
            common_moe_fit_plan resident = p;
            resident.recommended_n_cpu_moe = 0;
            common_params params3;
            llama_model_params mparams3 = llama_model_default_params();
            llama_context_params cparams3 = llama_context_default_params();
            require(common_moe_fit_apply(resident, params3, mparams3, cparams3) == 0,
                    "a resident plan applies no host layers");
            require(params3.moe_cache_size == 0, "a resident plan applies no cache without forced host placement");

            // ... but a user-forced host override keeps the cache: the planner
            // could not see the override when it sized the surplus.
            common_params params4;
            params4.tensor_buft_overrides.push_back({ "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() });
            params4.tensor_buft_overrides.push_back({ nullptr, nullptr });
            llama_model_params mparams4 = llama_model_default_params();
            llama_context_params cparams4 = llama_context_default_params();
            require(common_moe_fit_apply(resident, params4, mparams4, cparams4) == 0,
                    "a forced-host plan still applies no extra host layers");
            require(params4.moe_cache_size == 2048*MiB,
                    "a user-forced host override keeps the device cache");
        }

        std::cout << "[PASS] MoE fit planner math, persistence and invalidation\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}

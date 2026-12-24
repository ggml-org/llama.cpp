#include "npu_config.h"

#include "ggml-impl.h"
#include "ggml-openvino/ggml-decoder.h"
#include "ggml-openvino/ggml-openvino-extra.h"

#include <cstring>
#include <mutex>
#include <openvino/runtime/properties.hpp>
#include <string>

// The environment does not set the NPU compiler type. Set by ggml_openvino_npu_build_compile_config().
static bool npu_compiler_type_is_default = false;

// NPUW_LLM_GENERATE_HINT=BEST_PERF in GGML_OPENVINO_NPU_CONFIG. Set by ggml_openvino_npu_build_compile_config().
static bool npu_decode_best_perf = false;

// GGML_OPENVINO_NPU_CONFIG sets NPUW_FUNCALL_ASYNC. Set by ggml_openvino_npu_build_compile_config().
static bool npu_funcall_async_set = false;

ov::AnyMap ggml_openvino_npu_build_compile_config(const char * cache_dir) {
    ov::AnyMap compile_config = {
        {"NPU_COMPILER_DYNAMIC_QUANTIZATION", "YES"   },
        {"NPU_USE_NPUW",                      "YES"   },
        {"NPUW_DEVICES",                      "NPU"   },
        {"NPUW_FOLD",                         "YES"   },
        {"NPUW_WEIGHTS_BANK",                 "shared"},
        {"NPUW_FUNCALL_FOR_ALL",              "YES"   },
        {"NPUW_FUNCALL_ASYNC",                "YES"   },
        {"NPUW_DQ",                           "YES"   },
        {"NPUW_DQ_FULL",                      "NO"    },
    };
    if (cache_dir && strlen(cache_dir) > 0) {
        // Keep the default cache mode: CACHE_MODE=OPTIMIZE_SIZE makes the NPU plugin compile the NPUW submodels with
        // weights separation, which fails for them.
        compile_config["NPUW_CACHE_DIR"] = cache_dir;
    }
    // Copy an optional string env var into the compile config only when it is set and non-empty.
    auto set_compile_option_from_env = [&](const char * env_var, const char * config_key) {
        const char * value = ggml_openvino_getenv_str(env_var);
        if (value && strlen(value) > 0) {
            compile_config[config_key] = value;
        }
    };
    // Legacy alias for GGML_OPENVINO_NPU_CONFIG=NPU_COMPILATION_MODE_PARAMS=...
    set_compile_option_from_env("GGML_OPENVINO_NPU_COMPILE_CONFIG", "NPU_COMPILATION_MODE_PARAMS");
    // PLUGIN | DRIVER | PREFER_PLUGIN. The in-plugin compiler and the driver compiler can differ substantially in generated code quality for the same op. On the Intel NPU the driver compiler emits faster prefill kernels, matching OpenVINO GenAI, so default to DRIVER below.
    set_compile_option_from_env("GGML_OPENVINO_NPU_COMPILER_TYPE", "NPU_COMPILER_TYPE");
    // NPUW_FUNCALL_FOR_ALL=YES hangs the NPU (device lost via TDR) for context
    // lengths >= ~786 on the 2026.3 in-plugin compiler. Allow turning it off.
    set_compile_option_from_env("GGML_OPENVINO_NPUW_FUNCALL_FOR_ALL", "NPUW_FUNCALL_FOR_ALL");
    // Unfolds function calls into separate infer requests, trading memory for the
    // per-call dispatch overhead that repeated funcalls otherwise pay.
    set_compile_option_from_env("GGML_OPENVINO_NPUW_UNFOLD_IREQS", "NPUW_UNFOLD_IREQS");
    // The compiler runs one llvm worker per core by default; each carries its own
    // working set, so large graphs can exhaust host RAM. Capping the workers trades
    // compile time for peak memory.
    set_compile_option_from_env("GGML_OPENVINO_COMPILATION_NUM_THREADS", "COMPILATION_NUM_THREADS");
    // NPUW profiling dumps; need an OpenVINO build with NPU_PLUGIN_DEVELOPER_BUILD.
    set_compile_option_from_env("GGML_OPENVINO_NPUW_DUMP_SUBS", "NPUW_DUMP_SUBS");
    set_compile_option_from_env("GGML_OPENVINO_NPUW_DUMP_SUBS_DIR", "NPUW_DUMP_SUBS_DIR");
    set_compile_option_from_env("GGML_OPENVINO_NPUW_DUMP_SUBS_ON_FAIL", "NPUW_DUMP_SUBS_ON_FAIL");
    set_compile_option_from_env("GGML_OPENVINO_NPUW_DUMP_IO", "NPUW_DUMP_IO");
    // Comma-separated KEY=VALUE pairs appended last, so they override anything above.
    // Escape hatch for bisecting plugin options without a rebuild.
    ggml_openvino_apply_config_overrides(compile_config, ggml_openvino_getenv_str("GGML_OPENVINO_NPU_CONFIG"), "NPU");
    const char * npu_spec = ggml_openvino_getenv_str("GGML_OPENVINO_NPU_CONFIG");
    npu_funcall_async_set = npu_spec != nullptr && strstr(npu_spec, "NPUW_FUNCALL_ASYNC") != nullptr;
    // A property of the NPUW LLM pipeline, which the backend does not use: ggml_openvino_npu_decode_config() sets
    // the decode graph properties that it selects there.
    const auto hint = compile_config.find("NPUW_LLM_GENERATE_HINT");
    npu_decode_best_perf = hint != compile_config.end() && hint->second.as<std::string>() == "BEST_PERF";
    if (hint != compile_config.end()) {
        if (!npu_decode_best_perf) {
            GGML_LOG_WARN(
                "ggml-openvino: GGML_OPENVINO_NPU_CONFIG: NPUW_LLM_GENERATE_HINT=%s is ignored, use BEST_PERF\n",
                hint->second.as<std::string>().c_str());
        }
        compile_config.erase(hint);
    }
    npu_compiler_type_is_default = compile_config.find("NPU_COMPILER_TYPE") == compile_config.end();
    if (npu_compiler_type_is_default) {
        compile_config["NPU_COMPILER_TYPE"] = "DRIVER";
    }
    return compile_config;
}

bool ggml_openvino_npu_gdn_uses_plugin_compiler() {
    return ggml_openvino_is_npu() && npu_compiler_type_is_default;
}

ov::AnyMap ggml_openvino_npu_gdn_config(const ov::AnyMap & base) {
    ov::AnyMap gdn_config = base;
    if (ggml_openvino_npu_gdn_uses_plugin_compiler()) {
        gdn_config["NPU_COMPILER_TYPE"] = "PLUGIN";
    }
    return gdn_config;
}

ov::AnyMap ggml_openvino_npu_moe_config(const ov::AnyMap & base) {
    ov::AnyMap moe_config = base;
    // Same properties as the HOST_ROUTED hint of the NPUW LLM pipeline (apply_moe_config)
    moe_config.insert({"NPUW_ONLINE_PIPELINE", "REP"});
    moe_config.insert({"NPUW_ONLINE_KEEP_BLOCK_SIZE", "4"});
    moe_config.insert({"NPUW_UNFOLD_IREQS", "NO"});
    // NPUW keeps a pool of 8 infer requests per MoE layer for decode, caching the requests bound to a set of
    // experts. Each one holds NPU memory: with 40 MoE layers (Qwen3.6-35B-A3B) the pool fills the 18 GB the NPU can
    // address on a 32 GB system and the load hangs. A cache hit needs the same experts as an earlier token, which is
    // rare with 256 experts, so the pool is off by default.
    moe_config.insert({"NPUW_MOE_POOL_SIZE", "0"});
    // Prefill runs the routed experts in chunks of tokens. With 0 NPUW compiles 8 chunk sizes (16 to 512) and picks
    // one per expert call, which pads less; a positive size compiles only that one and uses less memory.
    moe_config.insert({"NPUW_MOE_TOKEN_CHUNK_SIZE", std::to_string(ggml_openvino_npu_moe_token_chunk())});
    static std::once_flag chunk_logged;
    std::call_once(chunk_logged, [&] {
        const std::string chunk = moe_config.at("NPUW_MOE_TOKEN_CHUNK_SIZE").as<std::string>();
        GGML_LOG_INFO("ggml-openvino: NPU MoE token chunk NPUW_MOE_TOKEN_CHUNK_SIZE=%s (%s)%s\n", chunk.c_str(),
                      chunk == "0" ? "8 sizes, 16 to 512, one picked per expert call" : "one fixed size",
                      base.count("NPUW_MOE_TOKEN_CHUNK_SIZE") ? ", set by GGML_OPENVINO_NPU_CONFIG" : "");
    });
    // tags are appended to the ones that are set
    auto append_tag = [&](const char * key, const std::string & tag) {
        auto it = moe_config.find(key);
        const std::string current = it == moe_config.end() ? "" : it->second.as<std::string>();
        if (current.empty()) {
            moe_config[key] = tag;
        } else if (("," + current + ",").find("," + tag + ",") == std::string::npos) {
            moe_config[key] = current + "," + tag;
        }
    };
    append_tag("NPUW_ONLINE_KEEP_BLOCKS_TAGGED", "expert");
    append_tag("NPUW_ONLINE_ISOLATE", "MOE");
    return moe_config;
}

ov::AnyMap ggml_openvino_npu_without_npuw(const ov::AnyMap & config) {
    ov::AnyMap out;
    for (const auto & kv : config) {
        if (kv.first.rfind("NPUW", 0) == 0 || kv.first == "NPU_USE_NPUW") {
            continue;
        }
        out.insert(kv);
    }
    return out;
}

bool ggml_openvino_npu_moe_prefill_async_off() {
    return ggml_openvino_is_npu() && !npu_funcall_async_set;
}

ov::AnyMap ggml_openvino_npu_prefill_config(const ov::AnyMap & base, const GgmlOvDecoder & decoder) {
    ov::AnyMap prefill_config = base;
    // Encoders run once as a prefill. Their base has no NPUW keys and they have no attention history.
    if (decoder.get_model_params().is_cacheless_attn && ggml_openvino_is_npu()) {
        ggml_openvino_apply_config_overrides(prefill_config, ggml_openvino_getenv_str("GGML_OPENVINO_NPU_ENCODER_CONFIG"),
                                             "NPU_ENCODER");
        return prefill_config;
    }
    // The function call pipeline speeds the decode up (about 4% on Qwen3.6-35B-A3B) and slows the MoE prefill down
    // (about 10%): the prefill graph of a MoE model runs without it, unless GGML_OPENVINO_NPU_CONFIG sets it.
    if (decoder.has_moe_block() && ggml_openvino_npu_moe_prefill_async_off()) {
        prefill_config["NPUW_FUNCALL_ASYNC"] = "NO";
        static std::once_flag async_logged;
        std::call_once(async_logged, [] {
            GGML_LOG_INFO("ggml-openvino: NPU MoE prefill graph: NPUW_FUNCALL_ASYNC=NO (the decode graph keeps YES)\n");
        });
    }
    if (ggml_openvino_npu_hfa_prefill_enabled()) {
        prefill_config["NPUW_ATTN_HISTORY_SIZE_INPUT"] = decoder.get_hfa_history_input_name();
        prefill_config["NPUW_ONLINE_PIPELINE"] = "REP";
        // keep the tags of a MoE graph
        const auto isolate = prefill_config.find("NPUW_ONLINE_ISOLATE");
        prefill_config["NPUW_ONLINE_ISOLATE"] =
            isolate != prefill_config.end() && !isolate->second.as<std::string>().empty() ?
                "ATTN," + isolate->second.as<std::string>() :
                std::string("ATTN");
        prefill_config["NPUW_ONLINE_KEEP_BLOCK_SIZE"] = "4";
        prefill_config["NPUW_UNFOLD_IREQS"] = "NO";
        prefill_config["NPUW_ATTN"] = "HFA";
        prefill_config["NPUW_ATTN_HFA_FUSED"] = "YES";
    }
    return prefill_config;
}

ov::AnyMap ggml_openvino_npu_decode_config(const ov::AnyMap & base, const std::string & device) {
    ov::AnyMap decode_config = base;
    if (device == "NPU" && ggml_openvino_npu_decode_unfold_enabled() &&
        decode_config.find("NPUW_UNFOLD_IREQS") == decode_config.end()) {
        decode_config["NPUW_UNFOLD_IREQS"] = "YES";
    }
    // the generate config of the NPUW LLM pipeline for BEST_PERF: the decode graph is one NPUW subgraph
    if (device == "NPU" && npu_decode_best_perf) {
        decode_config.insert({"NPUW_ONLINE_PIPELINE", "NONE"});
    }
    return decode_config;
}

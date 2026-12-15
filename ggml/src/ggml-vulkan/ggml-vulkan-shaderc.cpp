// This file doesn't use ggml-base, so that it can be built into its own shared library. Errors are returned to the caller.
#include "ggml-vulkan-shaderc.h"

#include <shaderc/shaderc.hpp>
#if !defined(NDEBUG) || defined(GGML_VULKAN_VALIDATE)
#include <spirv-tools/libspirv.h>
#endif

#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

class shader_includer : public shaderc::CompileOptions::IncluderInterface {
    struct include_result : shaderc_include_result {
        std::string name;
    };

    shaderc_include_result * GetInclude(const char * name, shaderc_include_type, const char *, size_t) override {
        auto * result = new include_result{};
        result->content = ggml_vk_embedded_shader_source(name, &result->content_length);
        if (result->content) {
            result->name = name;
        } else {
            result->content = "shader source not embedded";
            result->content_length = strlen(result->content);
        }
        result->source_name = result->name.c_str();
        result->source_name_length = result->name.size();
        return result;
    }

    void ReleaseInclude(shaderc_include_result * result) override {
        delete static_cast<include_result *>(result);
    }
};

std::vector<uint32_t> compile_variant(size_t size, const char * data, std::string & error) {
    // The generator writes a header line followed by one NAME=VALUE macro per line.
    std::istringstream recipe(std::string(data, size));
    std::string name, filename;
    bool spv16;
    if (!(recipe >> name >> filename >> spv16)) {
        error = "invalid shader recipe";
        return {};
    }
    recipe.ignore(1, '\n');

    size_t source_size;
    const char * source = ggml_vk_embedded_shader_source(filename.c_str(), &source_size);
    if (!source) {
        error = "shader source " + filename + " is not embedded";
        return {};
    }

    static const shaderc::Compiler compiler;
    if (!compiler.IsValid()) {
        error = "Shaderc failed to initialize";
        return {};
    }
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, spv16 ? shaderc_env_version_vulkan_1_3 : shaderc_env_version_vulkan_1_2);
    options.SetTargetSpirv(spv16 ? shaderc_spirv_version_1_6 : shaderc_spirv_version_1_5);
    // spirv-opt workarounds for CM1 (#10734), BF16 (#15344), RoPE (#16860), and SPV_VALVE_mixed_float_dot_product.
    if (name.find("_cm1") == std::string::npos && name.find("bf16") == std::string::npos &&
        name.find("rope") == std::string::npos && name.find("_dot2") == std::string::npos) {
        options.SetOptimizationLevel(shaderc_optimization_level_performance);
    }
#ifdef GGML_VULKAN_SHADER_DEBUG_INFO
    options.SetGenerateDebugInfo();
#endif
    options.SetIncluder(std::make_unique<shader_includer>());
    for (std::string line; std::getline(recipe, line);) {
        size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) {
            error = "invalid macro in shader recipe " + name + ": " + line;
            return {};
        }
        options.AddMacroDefinition(line.substr(0, eq), line.substr(eq + 1));
    }

    auto result = compiler.CompileGlslToSpv(source, source_size, shaderc_compute_shader, filename.c_str(), options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
        error = "Shaderc failed to compile " + name + " (" + filename + "): " + result.GetErrorMessage();
        return {};
    }
#if !defined(NDEBUG) || defined(GGML_VULKAN_VALIDATE)
    spv_context context = spvContextCreate(spv16 ? SPV_ENV_VULKAN_1_3 : SPV_ENV_VULKAN_1_2);
    spv_diagnostic diagnostic = nullptr;
    if (spvValidateBinary(context, result.cbegin(), result.cend() - result.cbegin(), &diagnostic) != SPV_SUCCESS) {
        error = "SPIR-V validation failed for " + name + ": " + (diagnostic ? diagnostic->error : "no diagnostic");
    }
    spvDiagnosticDestroy(diagnostic);
    spvContextDestroy(context);
    if (!error.empty()) {
        return {};
    }
#endif
    return {result.cbegin(), result.cend()};
}

} // namespace

const uint32_t * ggml_vk_compile_shader(size_t size, const char * data, size_t * word_count, const char ** error) {
    // Specializations and devices can share the original module. Device-specific SPIR-V edits use a copy.
    struct entry {
        std::once_flag once;
        std::vector<uint32_t> spirv;
        std::string error;
    };
    static std::mutex mutex;
    static std::unordered_map<std::string, entry> cache;
    std::string key(data, size);
    entry * shader;
    {
        std::lock_guard<std::mutex> guard(mutex);
        shader = &cache[std::move(key)];
    }
    std::call_once(shader->once, [&] { shader->spirv = compile_variant(size, data, shader->error); });
    if (shader->spirv.empty()) {
        *error = shader->error.c_str();
        return nullptr;
    }
    *word_count = shader->spirv.size();
    return shader->spirv.data();
}

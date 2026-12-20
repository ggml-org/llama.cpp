#pragma once

#include <cstddef>
#include <cstdint>

// GGML_VULKAN_SHADERC_SHARED builds Shaderc into its own shared library, so its symbols stay private when ggml-vulkan is a static library.
#if defined(GGML_VK_SHADERC_SHARED)
#    if defined(_WIN32)
#        if defined(GGML_VK_SHADERC_BUILD)
#            define GGML_VK_SHADERC_API __declspec(dllexport)
#        else
#            define GGML_VK_SHADERC_API __declspec(dllimport)
#        endif
#    else
#        define GGML_VK_SHADERC_API __attribute__((visibility("default")))
#    endif
#else
#    define GGML_VK_SHADERC_API
#endif

const char * ggml_vk_embedded_shader_source(const char * name, size_t * size);

// Compile a recipe with an optional epilogue. Set optimize to 0 to skip spirv-opt.
// The SPIR-V or error is valid during the callback.
extern "C" GGML_VK_SHADERC_API void ggml_vk_compile_shader_variant(size_t size, const char * data, const char * epilogue,
    size_t epilogue_size, size_t n_slots, int optimize, void (*receive)(void *, const uint32_t *, size_t, const char *), void * user);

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

// Compiles a shader variant from its recipe on first use and returns its SPIR-V. On failure it returns nullptr and sets *error.
extern "C" GGML_VK_SHADERC_API const uint32_t * ggml_vk_compile_shader(size_t size, const char * data, size_t * word_count, const char ** error);

// Compile a generated variant without caching its SPIR-V. The result is valid during the callback.
extern "C" GGML_VK_SHADERC_API void ggml_vk_compile_shader_variant(size_t size, const char * data, const char * epilogue,
    size_t epilogue_size, size_t n_slots, void (*receive)(void *, const uint32_t *, size_t, const char *), void * user);

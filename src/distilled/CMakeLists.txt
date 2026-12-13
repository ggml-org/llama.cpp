# Distilled model plugins are registered here (see docs/distilled/README.md).

option(LLAMA_DISTILLED_STUB "llama-distilled: build stub reference plugin" ON)

if (LLAMA_DISTILLED_STUB AND NOT EMSCRIPTEN)
    add_subdirectory(stub)
endif()

option(LLAMA_DISTILLED_METAL "llama-distilled: build Metal distilled plugins" ${GGML_METAL})

if (LLAMA_DISTILLED_METAL AND APPLE)
    add_subdirectory(qwen4-35b-a3b/metal)
endif()

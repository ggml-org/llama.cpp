# Distilled model plugins are registered here (see docs/distilled/README.md).

option(LLAMA_DISTILLED_STUB "llama-distilled: build stub reference plugin" ON)

if (LLAMA_DISTILLED_STUB AND NOT EMSCRIPTEN)
    add_subdirectory(stub)
endif()

# Distilled model plugins are registered here (see docs/distilled/README.md).

option(LLAMA_DISTILLED_STUB "llama-distilled: build stub reference plugin" ON)

if (LLAMA_DISTILLED_STUB AND NOT EMSCRIPTEN)
    add_subdirectory(stub)
endif()

set(_distilled_hex_default OFF)
if (GGML_HEXAGON AND NOT GGML_HEXAGON_STUB)
    set(_distilled_hex_default ON)
endif()
option(LLAMA_DISTILLED_HEXAGON "llama-distilled: build Hexagon distilled plugins" ${_distilled_hex_default})

if (LLAMA_DISTILLED_HEXAGON AND NOT GGML_HEXAGON_STUB)
    set(_distilled_hex_sdk "${HEXAGON_SDK_ROOT}")
    if (NOT _distilled_hex_sdk AND DEFINED ENV{HEXAGON_SDK_ROOT})
        set(_distilled_hex_sdk "$ENV{HEXAGON_SDK_ROOT}")
    endif()

    if (_distilled_hex_sdk AND IS_DIRECTORY "${_distilled_hex_sdk}")
        set(HEXAGON_SDK_ROOT "${_distilled_hex_sdk}")
        set(LLAMA_DISTILLED_HEXAGON_ARCHS "v81;v85" CACHE STRING "Hexagon HTP architectures to build for distilled plugins (v81, v85)")
        set(LLAMA_DISTILLED_HTP_BUILD_TYPE "Release" CACHE STRING "HTP skel build type for distilled Hexagon plugins")
        option(LLAMA_DISTILLED_HTP_DEBUG "Enable HTP FARF debug logs in distilled Hexagon skels" OFF)
        option(LLAMA_DISTILLED_HEXAGON_TRACE "llama-distilled-hexagon: compile in per-thread/DMA/HMX trace and PMU profiling" OFF)
        if (GGML_HEXAGON_HTP_DEBUG)
            set(LLAMA_DISTILLED_HTP_DEBUG ON)
        endif()

        add_subdirectory(qwen4-35b-a3b/hexagon)
    else()
        message(STATUS "llama-distilled: HEXAGON_SDK_ROOT not set, skipping distilled Hexagon targets")
    endif()
elseif (LLAMA_DISTILLED_HEXAGON AND GGML_HEXAGON_STUB)
    message(STATUS "llama-distilled: GGML_HEXAGON_STUB is ON, skipping distilled Hexagon targets")
endif()

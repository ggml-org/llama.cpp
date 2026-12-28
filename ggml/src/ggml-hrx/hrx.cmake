# Configure the HRX runtime and Loom compiler for static linking into the backend.
if(CMAKE_VERSION VERSION_LESS 3.26)
    message(FATAL_ERROR "GGML_HRX requires CMake 3.26 or newer")
endif()

set(GGML_HRX_VERSION "0.2.0")
set(GGML_HRX_SOURCE_DIR "$ENV{GGML_HRX_SOURCE_DIR}" CACHE PATH "Local HRX source directory (download if empty)")
if(NOT GGML_HRX_SOURCE_DIR)
    include(FetchContent)
    set(GGML_HRX_SHA256 "6b1111ddc1eb992a5458a4f68f64ab39c1d21d894f1afc0f7bfdcad4522e9e94")

    # Fetch only the sources. Add HRX below with its own build options.
    FetchContent_Declare(hrx
        URL "https://github.com/ROCm/hrx-system/archive/refs/tags/v${GGML_HRX_VERSION}.tar.gz"
        URL_HASH "SHA256=${GGML_HRX_SHA256}"
        SOURCE_SUBDIR unused)
    FetchContent_MakeAvailable(hrx)
    set(GGML_HRX_SOURCE_DIR "${hrx_SOURCE_DIR}")
elseif(NOT EXISTS "${GGML_HRX_SOURCE_DIR}/libhrx/build_tools/cmake/hrx_project.cmake")
    message(FATAL_ERROR "GGML_HRX_SOURCE_DIR must point to the HRX v${GGML_HRX_VERSION} sources. See docs/build.md.")
endif()

function(ggml_hrx_add_source)
    set(BUILD_SHARED_LIBS OFF)
    set(IREE_BUILD_TESTS OFF)
    set(IREE_BUILD_BENCHMARKS OFF)
    set(IREE_ENABLE_WERROR_FLAG OFF)
    set(IREE_ENABLE_POSITION_INDEPENDENT_CODE ON)
    set(IREE_HAL_DRIVER_AMD_XDNA OFF)
    set(LIBHRX_BUILD ON)
    set(LIBHRX_BUILD_CTS OFF)
    set(LIBHRX_BUILD_PASSTHROUGH OFF)
    set(LIBHRX_BUILD_HIP_BINDING OFF)
    set(LOOM_BUILD ON)
    set(LOOM_TARGET_ALL_AMD_GPU ON)
    set(LOOM_IMPORT_CXX OFF)
    set(LOOM_LINK_SHARED_TOOLS OFF)
    set(LOOM_SERVE_IMAGE_INPUT OFF)
    set(LOOM_SERVE_AUDIO_CODECS "")
    # ggml's fatal warning flags must not apply to the third-party sources.
    get_directory_property(ggml_compile_options COMPILE_OPTIONS)
    if(LINUX)
        add_compile_options(-Wno-error -w)
    endif()
    add_subdirectory("${GGML_HRX_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/hrx" EXCLUDE_FROM_ALL SYSTEM)
    set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "${ggml_compile_options}")
endfunction()

ggml_hrx_add_source()
set(GGML_HRX_LOOM_LINK "$<TARGET_FILE:loom_tools_loom-link_loom-link>")

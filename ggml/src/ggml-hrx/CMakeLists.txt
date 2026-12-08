set(HRX_SOURCE_DIR "" CACHE PATH "Optional HRX source tree to build instead of using installed hrx and loomc packages")

if(HRX_SOURCE_DIR)
    include(ExternalProject)
    include(GNUInstallDirs)

    get_filename_component(HRX_SOURCE_DIR "${HRX_SOURCE_DIR}" ABSOLUTE)
    if(NOT EXISTS "${HRX_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "HRX_SOURCE_DIR does not contain a CMakeLists.txt: ${HRX_SOURCE_DIR}")
    endif()

    set(GGML_HRX_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/hrx")
    set(GGML_HRX_BUILD_DIR "${GGML_HRX_PREFIX}/src/ggml-hrx-deps-build")
    set(GGML_HRX_LIB "${GGML_HRX_BUILD_DIR}/libhrx/src/libhrx/${CMAKE_SHARED_LIBRARY_PREFIX}hrx${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(GGML_LOOMC_LIB "${GGML_HRX_BUILD_DIR}/loom/binding/c/${CMAKE_SHARED_LIBRARY_PREFIX}loomc${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(GGML_HRX_LOOM_LINK "${GGML_HRX_BUILD_DIR}/loom/src/loom/tools/loom-link/loom-link${CMAKE_EXECUTABLE_SUFFIX}")
    set(GGML_HRX_LOOM_FORMAT "${GGML_HRX_BUILD_DIR}/loom/src/loom/tools/loom-format/loom-format${CMAKE_EXECUTABLE_SUFFIX}")
    # AMD's line builds loom-benchmark too; the hrx-system this line holds (engine config/hrx-system-hold.config) has
    # no such tool, and nothing in this build uses it, so it is built only where the source tree has it.
    set(GGML_HRX_LOOM_BENCHMARK_TARGET "")
    set(GGML_HRX_LOOM_BENCHMARK "")
    if(EXISTS "${HRX_SOURCE_DIR}/loom/src/loom/tools/loom-benchmark")
        set(GGML_HRX_LOOM_BENCHMARK_TARGET loom_tools_loom-benchmark_loom-benchmark)
        set(GGML_HRX_LOOM_BENCHMARK "${GGML_HRX_BUILD_DIR}/loom/src/loom/tools/loom-benchmark/loom-benchmark${CMAKE_EXECUTABLE_SUFFIX}")
    endif()
    set(GGML_HRX_DEPS_TARGET ggml-hrx-deps)

    set(GGML_HRX_CMAKE_ARGS
        -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
        -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        # engine#1461: an ExternalProject configures with a FRESH cache, so the C/CXX flags the parent was
        # given do not arrive here by themselves - and these deps are where Loom's __FILE__ lives
        # (libloomc.so.0 carried 7 build-machine paths into the shipped payload). The engine hands
        # llama.cpp -ffile-prefix-map entries for its source tree, its add-on and its build tree
        # (cmake/hrx.cmake's ONEBIT_HRX_PATH_MAP_FLAGS), and this passes them on. Empty when the parent
        # sets none, so a plain llama.cpp build is unchanged.
        -DCMAKE_C_FLAGS=${CMAKE_C_FLAGS}
        -DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}
        -DIREE_BUILD_TESTS=OFF
        -DIREE_BUILD_BENCHMARKS=OFF
        # hrx-system 5fbb30ba84 (the owned-group re-architecture) rewrote the option set. Measured on this tree, the old
        # block was mostly INERT -- CMake never declares these names any more, so they land in the cache as
        # IREE_HAL_DRIVER_AMDGPU:UNINITIALIZED=ON / ..._LOCAL_SYNC / ..._LOCAL_TASK / ..._NULL and change nothing:
        #   IREE_HAL_DRIVER_AMDGPU     -> renamed IREE_HAL_DRIVER_AMD_GPU (amdgpu/rdna/cdna); the AMD engines are ON by
        #                                default through IREE_HAL_DRIVER_AMD, which is why the old line "worked".
        #   LOCAL_SYNC/LOCAL_TASK/NULL -> gone; the task driver is IREE_HAL_DRIVER_TASK and defaults on with threads.
        #   IREE_HAL_DRIVER_DEFAULTS=OFF -> still real, but now the default, and it only feeds Vulkan/WebGPU.
        #   LIBHRX_BUILD_CTS=OFF       -> still real (declared INTERNAL), and the only flag of the block that did
        #                                anything; nothing here needs the CTS off, so it stays at its default.
        # A driver selected by a dead variable is a recipe that lies about what it builds, so name the engine: AMD GPU
        # explicitly, everything else at the pinned tree's defaults.
        -DIREE_HAL_DRIVER_AMD_GPU=ON
        # The AMD GPU engine needs libamdf (iree_runtime_project.cmake: "The native AMD HAL engines require AMDF_BUILD").
        # hrx-system defaults AMDF_BUILD to ON only when the option is first declared, and option() never overrides a
        # cached value, so a persistent build tree whose deps cache already holds AMDF_BUILD:BOOL=OFF keeps it and fails
        # to configure (engine #3809's hrx_build, 2026-12-05: the runner's cache had OFF, a fresh tree had ON). Passing it
        # on every configure overrides the cache.
        -DAMDF_BUILD=ON
    )
    if(IREE_ROCM_PATH)
        list(APPEND GGML_HRX_CMAKE_ARGS -DIREE_ROCM_PATH=${IREE_ROCM_PATH})
    endif()

    # GCC 15's -Warray-bounds mis-fires inside the bundled IREE async continuation iterator:
    #   runtime/src/iree/async/util/continuation.h:75
    #     iterator->operations.values[iterator->next_head_index - 1]->flags
    # That index is an unsigned iree_host_size_t (`next_head_index`, continuation.h:47) which is *pre-incremented* in the
    # do-while body before the subscript is evaluated, and the early return above the loop proves it is < count on entry -
    # so whenever the subscript is evaluated the index is in 0..count-1 and the access is in bounds. GCC 15 inlines this
    # header and its value-range analysis loses the ">= 1 after the pre-increment" fact across the do-while, so it warns
    # about a hypothetical index of -1 (a warning we reproduced on gcc 15.2.0; the same source built here on Oct 31 with an
    # earlier compiler).
    #
    # A second GCC 15 false positive sits behind the first, in loom's AIE2P transpose lowering:
    #   loom/src/loom/target/arch/amd/xdna/aie2p/lower/transpose.c:366
    #     for (lane = lane_count; lane < padded_lane_count; ++lane) source_lanes[lane] = (uint8_t)lane;
    # reported as "writing 16 bytes into a region of size 15" at offset [113,128] of a 128-byte array. The write is in
    # bounds because `lane_count` is bounded by 128 for every type the carrier table admits (vector_carrier.c: I1 <= 128,
    # accumulator <= 2048/bit_count, ordinary <= 1024/bit_count), so the power-of-two `padded_lane_count` is <= 128 too. GCC
    # vectorises the fill and cannot see that invariant, which is established in another translation unit.
    #
    # The third is not a false positive, and it is the reason the list has three entries: loom/tooling/testbench/
    # expectation.c:1112 formats "(int)name.size, name.data" with `%.*s`, and an empty string view can carry a NULL data
    # pointer, so a NULL can reach %s - latent UB, in an error-message path of a testbench tool, in AMD's tree (which this
    # fork must not modify). Demoting it here is the only place we can act on it; it cannot change any shipped code path.
    #
    # Only the -Werror promotions are dropped, only for the deps build, and only on GCC >= 15: an older compiler or the outer
    # build keeps -Werror for all three, so a real out-of-bounds elsewhere still fails the build. -Wno-error= rather than
    # -Wno- keeps every diagnostic in the log.
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
        set(GGML_HRX_DEPS_GCC15_FLAGS
            " -Wno-error=array-bounds -Wno-error=stringop-overflow -Wno-error=format-overflow")
        list(APPEND GGML_HRX_CMAKE_ARGS
            "-DCMAKE_C_FLAGS=${CMAKE_C_FLAGS}${GGML_HRX_DEPS_GCC15_FLAGS}"
            "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}${GGML_HRX_DEPS_GCC15_FLAGS}")
    endif()
    if(FETCHCONTENT_BASE_DIR)
        list(APPEND GGML_HRX_CMAKE_ARGS -DFETCHCONTENT_BASE_DIR=${FETCHCONTENT_BASE_DIR})
    endif()

    ExternalProject_Add(ggml-hrx-deps
        SOURCE_DIR "${HRX_SOURCE_DIR}"
        PREFIX "${GGML_HRX_PREFIX}"
        CMAKE_ARGS ${GGML_HRX_CMAKE_ARGS}
        BUILD_ALWAYS TRUE
        BUILD_COMMAND ${CMAKE_COMMAND} --build . --target hrx loomc_shared loom_tools_loom-link_loom-link loom_tools_loom-format_loom-format ${GGML_HRX_LOOM_BENCHMARK_TARGET} --config ${CMAKE_BUILD_TYPE}
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS "${GGML_HRX_LIB}" "${GGML_LOOMC_LIB}" "${GGML_HRX_LOOM_LINK}" "${GGML_HRX_LOOM_FORMAT}" ${GGML_HRX_LOOM_BENCHMARK}
        UPDATE_COMMAND ""
    )

    add_library(hrx::hrx SHARED IMPORTED GLOBAL)
    set_target_properties(hrx::hrx PROPERTIES
        IMPORTED_LOCATION "${GGML_HRX_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${HRX_SOURCE_DIR}/libhrx/include")
    add_dependencies(hrx::hrx ggml-hrx-deps)

    add_library(loomc::loomc SHARED IMPORTED GLOBAL)
    set_target_properties(loomc::loomc PROPERTIES
        IMPORTED_LOCATION "${GGML_LOOMC_LIB}"
        INTERFACE_INCLUDE_DIRECTORIES "${HRX_SOURCE_DIR}/loom/binding/c/include"
        INTERFACE_COMPILE_DEFINITIONS LOOMC_USING_SHARED_LIBRARY)
    add_dependencies(loomc::loomc ggml-hrx-deps)
else()
    find_package(hrx CONFIG REQUIRED)
    find_package(loomc CONFIG REQUIRED)
    # find_package imports its targets into THIS directory scope, and tests/ (a sibling) links hrx::hrx and
    # loomc::loomc directly. Promote them so the installed-package build configures at all; the
    # HRX_SOURCE_DIR branch above already declares its own copies GLOBAL for the same reason.
    foreach(_hrx_package_target IN ITEMS hrx::hrx loomc::loomc)
        if(TARGET ${_hrx_package_target})
            set_target_properties(${_hrx_package_target} PROPERTIES IMPORTED_GLOBAL TRUE)
        endif()
    endforeach()
    find_program(GGML_HRX_LOOM_LINK NAMES loom-link)
    find_program(GGML_HRX_LOOM_FORMAT NAMES loom-format)
    find_program(GGML_HRX_LOOM_BENCHMARK NAMES loom-benchmark)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT "binary" CACHE STRING "Embedded Loom corpus source format: text or binary")
set_property(CACHE GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT PROPERTY STRINGS text binary)
if(GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT STREQUAL "binary")
    if(NOT GGML_HRX_LOOM_LINK OR NOT GGML_HRX_LOOM_FORMAT)
        message(FATAL_ERROR "GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT=binary requires loom-link and loom-format")
    endif()
    set(GGML_HRX_KERNEL_CORPUS_TOOL_ARGS
        --loom-link "${GGML_HRX_LOOM_LINK}"
        --loom-format "${GGML_HRX_LOOM_FORMAT}"
    )
    set(GGML_HRX_KERNEL_CORPUS_TOOL_DEPENDS
        "${GGML_HRX_LOOM_LINK}"
        "${GGML_HRX_LOOM_FORMAT}"
    )
elseif(NOT GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT STREQUAL "text")
    message(FATAL_ERROR "Unsupported GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT: ${GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT}")
endif()

set(GGML_HRX_QWEN_MOE_KERNEL_CORPUS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernel-corpus/kernels/qwen_moe")
set(GGML_HRX_QWEN_MOE_KERNEL_CORPUS_MANIFEST "${GGML_HRX_QWEN_MOE_KERNEL_CORPUS_DIR}/manifest.json")
set(GGML_HRX_HRX_KERNEL_CORPUS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernel-corpus/kernels/hrx")
set(GGML_HRX_HRX_KERNEL_CORPUS_MANIFEST "${GGML_HRX_HRX_KERNEL_CORPUS_DIR}/manifest.json")
set(GGML_HRX_QWEN_KERNEL_CORPUS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernel-corpus/kernels/qwen")
set(GGML_HRX_QWEN_KERNEL_CORPUS_MANIFEST "${GGML_HRX_QWEN_KERNEL_CORPUS_DIR}/manifest.json")
set(GGML_HRX_LOOM_LIBS_KERNEL_CORPUS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernel-corpus/kernels/loom-libs")
set(GGML_HRX_LOOM_LIBS_KERNEL_CORPUS_MANIFEST "${GGML_HRX_LOOM_LIBS_KERNEL_CORPUS_DIR}/manifest.json")
set(GGML_HRX_KERNEL_CORPUS_MANIFESTS
    "${GGML_HRX_QWEN_MOE_KERNEL_CORPUS_MANIFEST}"
    "${GGML_HRX_HRX_KERNEL_CORPUS_MANIFEST}"
    "${GGML_HRX_QWEN_KERNEL_CORPUS_MANIFEST}"
    "${GGML_HRX_LOOM_LIBS_KERNEL_CORPUS_MANIFEST}"
)
set(GGML_HRX_KERNEL_CORPUS_MANIFEST_ARGS
    --manifest "${GGML_HRX_QWEN_MOE_KERNEL_CORPUS_MANIFEST}"
    --corpus-dir "${GGML_HRX_QWEN_MOE_KERNEL_CORPUS_DIR}"
    --manifest "${GGML_HRX_HRX_KERNEL_CORPUS_MANIFEST}"
    --corpus-dir "${GGML_HRX_HRX_KERNEL_CORPUS_DIR}"
    --manifest "${GGML_HRX_QWEN_KERNEL_CORPUS_MANIFEST}"
    --corpus-dir "${GGML_HRX_QWEN_KERNEL_CORPUS_DIR}"
    --manifest "${GGML_HRX_LOOM_LIBS_KERNEL_CORPUS_MANIFEST}"
    --corpus-dir "${GGML_HRX_LOOM_LIBS_KERNEL_CORPUS_DIR}"
)
set(GGML_HRX_KERNEL_CORPUS_SOURCES_INC "${CMAKE_CURRENT_BINARY_DIR}/kernel-corpus-sources.inc")
set(GGML_HRX_KERNEL_CORPUS_QWEN_INC "${CMAKE_CURRENT_BINARY_DIR}/kernel-corpus-qwen.inc")
set(GGML_HRX_KERNEL_CORPUS_CATALOG_INC "${CMAKE_CURRENT_BINARY_DIR}/kernel-corpus-catalog.inc")
set(GGML_HRX_KERNEL_CORPUS_DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/kernel-corpus.d")

add_custom_command(
    OUTPUT
        "${GGML_HRX_KERNEL_CORPUS_SOURCES_INC}"
        "${GGML_HRX_KERNEL_CORPUS_QWEN_INC}"
        "${GGML_HRX_KERNEL_CORPUS_CATALOG_INC}"
    COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_kernel_corpus.py"
        --source-output "${GGML_HRX_KERNEL_CORPUS_SOURCES_INC}"
        --corpus-output "${GGML_HRX_KERNEL_CORPUS_QWEN_INC}"
        --catalog-output "${GGML_HRX_KERNEL_CORPUS_CATALOG_INC}"
        ${GGML_HRX_KERNEL_CORPUS_MANIFEST_ARGS}
        --source-format "${GGML_HRX_KERNEL_CORPUS_SOURCE_FORMAT}"
        ${GGML_HRX_KERNEL_CORPUS_TOOL_ARGS}
        --depfile "${GGML_HRX_KERNEL_CORPUS_DEPFILE}"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_kernel_corpus.py"
        ${GGML_HRX_KERNEL_CORPUS_MANIFESTS}
        ${GGML_HRX_KERNEL_CORPUS_TOOL_DEPENDS}
    DEPFILE "${GGML_HRX_KERNEL_CORPUS_DEPFILE}"
    VERBATIM
)

option(GGML_HRX_BUNDLE_RUNTIME_LIBS "Bundle HRX/ROCm runtime libraries next to the HRX backend" OFF)
set(GGML_HRX_BUNDLE_LIBRARY_DIRS "" CACHE STRING "Library directories to scan when GGML_HRX_BUNDLE_RUNTIME_LIBS=ON")

add_library(ggml-hrx-kernel-corpus STATIC
    status.h
    kernel-corpus/kernel-corpus-json.cpp
    kernel-corpus/kernel-corpus-json.h
    kernel-corpus/kernel-corpus-catalog-verify.h
    kernel-corpus/kernel-corpus-catalog.h
    kernel-corpus/kernel-corpus.cpp
    kernel-corpus/kernel-corpus.h
    kernel-corpus/kernel-types.h
    "${GGML_HRX_KERNEL_CORPUS_SOURCES_INC}"
    "${GGML_HRX_KERNEL_CORPUS_QWEN_INC}"
    "${GGML_HRX_KERNEL_CORPUS_CATALOG_INC}"
)
if(GGML_HRX_DEPS_TARGET)
    add_dependencies(ggml-hrx-kernel-corpus ${GGML_HRX_DEPS_TARGET})
endif()
target_include_directories(ggml-hrx-kernel-corpus PUBLIC . PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" ../../../vendor)
target_compile_features(ggml-hrx-kernel-corpus PRIVATE cxx_std_17)
set_target_properties(ggml-hrx-kernel-corpus PROPERTIES POSITION_INDEPENDENT_CODE ON)

ggml_add_backend_library(ggml-hrx
    backend-buffer-binding.cpp
    hrx-1bit-safety.cpp
    host-weight-placement.cpp
    placement-classification.cpp
    model-buffer-from-mmap.cpp
    backend-buffer-binding.h
    backend-context.h
    host-weight-placement.h
    model-buffer-from-mmap.h
    dispatch/command-plan-metadata.cpp
    dispatch/command-plan-metadata.h
    dispatch/command-plan.h
    dispatch/command-program-bindings.cpp
    dispatch/command-program-bindings.h
    dispatch/command-program-dump.cpp
    dispatch/dispatch-shape-log.cpp
    dispatch/command-program-dump.h
    dispatch/command-program-diagnostics.cpp
    dispatch/command-program-diagnostics.h
    dispatch/command-program.cpp
    dispatch/command-program.h
    dispatch/command-program-resolver.cpp
    dispatch/command-program-resolver.h
    dispatch/dispatch-scheduler.cpp
    dispatch/dispatch-scheduler.h
    dispatch/dispatch.h
    dispatch/transient-allocator.cpp
    dispatch/transient-allocator.h
    dispatch/transient-reuse-guard.cpp
    dispatch/transient-reuse-guard.h
    dispatch_registration/common/dispatch-activation-publication.cpp
    dispatch_registration/common/iq-codebook-resource.cpp
    dispatch_registration/immutable-program-resource.cpp
    dispatch_registration/common/dispatch-binary.cpp
    dispatch_registration/common/dispatch-binary.h
    dispatch_registration/common/dispatch-common.cpp
    dispatch_registration/common/dispatch-common.h
    dispatch_registration/common/dispatch-copy.cpp
    dispatch_registration/common/dispatch-copy.h
    dispatch_registration/common/dispatch-flash-attention.cpp
    dispatch_registration/common/dispatch-flash-attention.h
    dispatch_registration/common/dispatch-gated-mul-mat-id.cpp
    dispatch_registration/common/dispatch-gated-mul-mat-id.h
    dispatch_registration/common/dispatch-gated-mul-mat.cpp
    dispatch_registration/common/dispatch-gated-mul-mat.h
    dispatch_registration/common/dispatch-gather-add.cpp
    dispatch_registration/common/dispatch-gather-add.h
    dispatch_registration/common/dispatch-get-rows.cpp
    dispatch_registration/common/dispatch-get-rows.h
    dispatch_registration/common/dispatch-get-rows-support.cpp
    dispatch_registration/common/dispatch-get-rows-support.h
    dispatch_registration/common/dispatch-glu.cpp
    dispatch_registration/common/dispatch-grouped-mul-mat.cpp
    dispatch_registration/common/dispatch-grouped-mul-mat.h
    dispatch_registration/common/dispatch-glu.h
    dispatch_registration/common/dispatch-mul-mat-id.cpp
    dispatch_registration/common/dispatch-mul-mat-id-common.h
    dispatch_registration/common/dispatch-mul-mat-id.h
    dispatch_registration/common/dispatch-moe-routing-layout.h
    dispatch_registration/common/dispatch-mul-mat.cpp
    dispatch_registration/common/dispatch-mul-mat-iq3-xxs.cpp
    dispatch_registration/common/dispatch-mul-mat-iq3-xxs.h
    dispatch_registration/common/dispatch-mul-mat-rocmfp4.cpp
    dispatch_registration/common/dispatch-mul-mat-rocmfp4.h
    dispatch_registration/common/dispatch-mul-mat-tail.cpp
    dispatch_registration/common/dispatch-mul-mat-tail.h
    dispatch_registration/common/dispatch-mul-mat-common.h
    dispatch_registration/common/dispatch-mul-mat-weight-format.h
    dispatch_registration/common/dispatch-mul-mat.h
    dispatch_registration/common/dispatch-amax-scale.cpp
    dispatch_registration/common/dispatch-amax-scale.h
    dispatch_registration/common/dispatch-rope-set-rows.cpp
    dispatch_registration/common/dispatch-rope-set-rows.h
    dispatch_registration/common/dispatch-rope-utils.h
    dispatch_registration/common/dispatch-rmsnorm.cpp
    dispatch_registration/common/dispatch-rmsnorm.h
    dispatch_registration/common/dispatch-scale.cpp
    dispatch_registration/common/dispatch-pad.cpp
    dispatch_registration/common/dispatch-pad.h
    dispatch_registration/common/dispatch-small-rows.cpp
    dispatch_registration/common/dispatch-small-rows.h
    dispatch_registration/common/dispatch-strided-elementwise.cpp
    dispatch_registration/common/dispatch-strided-elementwise.h
    dispatch_registration/common/dispatch-rmsnorm-strided.cpp
    dispatch_registration/common/dispatch-rmsnorm-strided.h
    dispatch_registration/common/dispatch-mul-mat-id-decode.cpp
    dispatch_registration/common/dispatch-mul-mat-id-decode.h
    dispatch_registration/common/dispatch-res-scale-pair.cpp
    dispatch_registration/common/dispatch-res-scale-pair.h
    dispatch_registration/common/dispatch-hadamard.cpp
    dispatch_registration/common/dispatch-hadamard.h
    dispatch_registration/common/dispatch-zaya-cca-conv.cpp
    dispatch_registration/common/dispatch-zaya-cca-conv.h
    dispatch_registration/common/dispatch-zaya-cca-qk-norm.cpp
    dispatch_registration/common/dispatch-zaya-cca-qk-norm.h
    dispatch_registration/common/dispatch-kquant-decode.cpp
    dispatch_registration/common/dispatch-kquant-decode.h
    dispatch_registration/common/dispatch-add-id.cpp
    dispatch_registration/common/dispatch-add-id.h
    dispatch_registration/common/dispatch-swiglu-oai.cpp
    dispatch_registration/common/dispatch-swiglu-oai.h
    dispatch_registration/common/moe-placement-guard.cpp
    dispatch_registration/common/moe-placement-guard.h
    dispatch_registration/common/dispatch-attention-sink.cpp
    dispatch_registration/common/dispatch-attention-sink.h
    dispatch_registration/common/dispatch-softplus.cpp
    dispatch_registration/common/dispatch-softplus.h
    dispatch_registration/common/dispatch-upscale.cpp
    dispatch_registration/common/dispatch-upscale.h
    dispatch_registration/common/dispatch-im2col.cpp
    dispatch_registration/common/dispatch-im2col.h
    dispatch_registration/common/dispatch-rope-vision.cpp
    dispatch_registration/common/dispatch-rope-vision.h
    dispatch_registration/common/dispatch-softmax-mask.cpp
    dispatch_registration/common/dispatch-softmax-mask.h
    dispatch_registration/common/dispatch-softmax-mask-sink.cpp
    dispatch_registration/common/dispatch-flash-attention-streams.cpp
    dispatch_registration/common/dispatch-flash-attention-streams.h
    dispatch_registration/common/dispatch-scale.h
    dispatch_registration/common/dispatch-unary.cpp
    dispatch_registration/common/dispatch-unary.h
    dispatch_registration/common/dispatch-i4-prefill-opt-in.cpp
    dispatch_registration/common/dispatch-i4-prefill-opt-in.h
    dispatch_registration/common/dispatch-row-chunks.cpp
    dispatch_registration/common/dispatch-row-chunks.h
    dispatch_registration/common/dispatch-query-chunks.cpp
    dispatch_registration/common/dispatch-query-chunks.h
    dispatch_registration/common/dispatch-token-chunks.cpp
    dispatch_registration/common/dispatch-token-chunks.h
    dispatch_registration/dispatch-fusion-order.cpp
    dispatch_registration/dispatch-fusion-order.h
    dispatch_registration/dispatch-registry.cpp
    dispatch_registration/dispatch-registry.h
    dispatch_registration/llm/dispatch-attention-qkv.cpp
    dispatch_registration/llm/dispatch-attention-qkv.h
    dispatch_registration/llm/dispatch-gated-delta-net.cpp
    dispatch_registration/llm/dispatch-gated-delta-net.h
    dispatch_registration/llm/dispatch-ssm-conv.cpp
    dispatch_registration/llm/dispatch-ssm-conv.h
    dispatch_registration/llm/dispatch-ssm-conv-chunked.cpp
    dispatch_registration/llm/dispatch-ssm-conv-chunked.h
    ubatch-token-limits.h
    dispatch_registration/qwen/dispatch-llm-profiles.h
    dispatch_registration/qwen/dispatch-llm-shapes.h
    dispatch_registration/qwen/dispatch-moe-router.cpp
    dispatch_registration/qwen/dispatch-moe-router.h
    dispatch_registration/qwen/dispatch-qwen.cpp
    dispatch_registration/qwen/dispatch-qwen.h
    dispatch_registration/qwen/dispatch-qwen-attention-postprocess.cpp
    dispatch_registration/qwen/dispatch-qwen-attention-postprocess.h
    dispatch_registration/qwen/dispatch-qwen-matmul.cpp
    dispatch_registration/qwen/dispatch-qwen-matmul.h
    dispatch_registration/qwen/dispatch-qwen-rmsnorm.cpp
    dispatch_registration/qwen/dispatch-qwen-rmsnorm.h
    dispatch_registration/qwen/dispatch-routed-ffn.cpp
    dispatch_registration/qwen/dispatch-routed-ffn.h
    status.h
    graph/graph.cpp
    graph/graph-diagnostics.cpp
    graph/graph-diagnostics.h
    graph/graph.h
    graph/graph-matcher.cpp
    graph/graph-matcher.h
    graph/graph-traversal.cpp
    graph/graph-traversal.h
    graph/op-params.cpp
    graph/op-params.h
    ggml-hrx.cpp
    ggml-hrx-dmabuf.cpp
    ggml-hrx-dmabuf.h
    fused-context-claim.h
    loom-jit.cpp
    graph/value-map.cpp
    graph/value-map.h
    runtime/command-program-executor.cpp
    runtime/hrx-sleeping-wait.cpp
    runtime/hrx-sleeping-wait.h
    runtime/command-program-executor.h
    runtime/compile-trace.cpp
    runtime/compile-trace.h
    runtime/graph-executor.cpp
    runtime/graph-executor.h
    runtime/graph-program-cache.cpp
    runtime/graph-program-cache-limit.cpp
    runtime/graph-program-cache-limit.h
    runtime/graph-program-budget.cpp
    runtime/graph-program-budget.h
    runtime/graph-record-order.cpp
    runtime/graph-record-order.h
    runtime/graph-program-cache.h
    runtime/host-memory.cpp
    runtime/host-memory.h
    runtime/host-memory-available.cpp
    runtime/failure-status.cpp
    runtime/host-memory-available.h
    runtime/host-memory-ternary.cpp
    runtime/host-memory-ternary.h
    runtime/host-weight-working-set.cpp
    runtime/host-weight-working-set.h
    dispatch/ternary-q4-0.h
    runtime/kernel-executable-cache.cpp
    runtime/kernel-executable-cache.h
    runtime/loom-kernel-jit.cpp
    runtime/loom-kernel-jit.h
    runtime/loom-jit-disk-cache.cpp
    runtime/loom-jit-disk-cache.h
    runtime/prepared-command-program-cache.cpp
    runtime/prepared-command-program-cache.h
    runtime/transient-arena.cpp
    runtime/transient-arena.h
    runtime/host-buffer-registry.cpp
    runtime/host-buffer-registry.h
    runtime/host-gap-profile.cpp
    runtime/host-gap-profile.h
)
target_link_libraries(ggml-hrx PRIVATE ggml-hrx-kernel-corpus hrx::hrx loomc::loomc)
target_include_directories(ggml-hrx PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}" ../../../vendor)
target_compile_definitions(ggml-hrx PRIVATE GGML_USE_HRX)
include("${CMAKE_CURRENT_SOURCE_DIR}/hip/ggml-hrx-hip.cmake")

if (GGML_HRX_BUNDLE_RUNTIME_LIBS)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/BundleRuntime.cmake")
    ggml_hrx_bundle_runtime(ggml-hrx)
endif()

add_executable(ggml-hrx-compile-kernel
    tools/compile-kernel.cpp
    tools/tool-utils.h
    loom-jit.cpp
)
target_link_libraries(ggml-hrx-compile-kernel PRIVATE hrx::hrx loomc::loomc)
target_include_directories(ggml-hrx-compile-kernel PRIVATE .)
target_compile_features(ggml-hrx-compile-kernel PRIVATE cxx_std_17)

add_executable(ggml-hrx-analyze-graph
    tools/analyze-graph.cpp
)
target_link_libraries(ggml-hrx-analyze-graph PRIVATE ggml-hrx ggml ggml-hrx-kernel-corpus)
target_include_directories(ggml-hrx-analyze-graph PRIVATE . ../../../vendor)
target_compile_features(ggml-hrx-analyze-graph PRIVATE cxx_std_17)

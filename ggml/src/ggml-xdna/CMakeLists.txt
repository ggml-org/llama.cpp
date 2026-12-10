if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT GGML_SYSTEM_ARCH STREQUAL "x86")
    message(FATAL_ERROR "GGML_XDNA requires Linux x86_64 (amdxdna kernel driver)")
endif()

find_path(XDNA_DRM_INCLUDE_DIR NAMES drm.h PATH_SUFFIXES drm libdrm REQUIRED)
find_package(Threads REQUIRED)

ggml_add_backend_library(ggml-xdna
    ggml-xdna.cpp
    xdna-bfp16.cpp
    xdna-bfp16.h
    xdna-chain.cpp
    xdna-chain.h
    xdna-device.cpp
    xdna-device.h
    xdna-gdnp.cpp
    xdna-gdnp.h
    xdna-gemm.cpp
    xdna-gemm.h
    xdna-gemv.cpp
    xdna-gemv.h
    xdna-glu.cpp
    xdna-glu.h
    xdna-insts.cpp
    xdna-insts.h
    xdna-moe.cpp
    xdna-moe.h
    xdna-overlay.cpp
    xdna-overlay.h
    xdna-runner.cpp
    xdna-runner.h
    xdna-workers.cpp
    xdna-workers.h
    ../../include/ggml-xdna.h
)

target_include_directories(ggml-xdna PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(ggml-xdna SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/uapi ${XDNA_DRM_INCLUDE_DIR})
target_link_libraries(ggml-xdna PRIVATE Threads::Threads)
target_compile_features(ggml-xdna PRIVATE cxx_std_17)

if (GGML_OPENMP_ENABLED)
    target_compile_definitions(ggml-xdna PRIVATE XDNA_OPENMP)
    target_link_libraries(ggml-xdna PRIVATE ${GGML_OPENMP_TARGET_CXX})
endif()

if (GGML_BACKEND_DL AND GGML_BACKEND_DIR)
    target_compile_definitions(ggml-xdna PRIVATE GGML_XDNA_DEFAULT_OVERLAY_DIR="${GGML_BACKEND_DIR}")
endif()

option(GGML_XDNA_BUILD_OVERLAYS "ggml: build XDNA NPU overlays from source using mlir-aie and Peano" OFF)
set(GGML_XDNA_MLIR_AIE_VENV "" CACHE PATH "ggml: Python virtual environment containing mlir_aie and llvm-aie")

if (GGML_XDNA_BUILD_OVERLAYS)
    if (NOT GGML_XDNA_MLIR_AIE_VENV)
        message(FATAL_ERROR "GGML_XDNA_BUILD_OVERLAYS requires GGML_XDNA_MLIR_AIE_VENV")
    endif()

    set(XDNA_OVERLAY_FILES
        xdna2-gemm-bfp16.pdi
        xdna2-gemm-bfp16.manifest
        xdna2-gemv-chain.pdi
        xdna2-gemv-chain.manifest
        xdna2-moe.pdi
        xdna2-moe.manifest
    )

    set(XDNA_OVERLAY_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/overlays)
    set(XDNA_OVERLAY_BUILT)
    foreach (overlay_file ${XDNA_OVERLAY_FILES})
        list(APPEND XDNA_OVERLAY_BUILT ${XDNA_OVERLAY_BUILD_DIR}/${overlay_file})
    endforeach()

    file(GLOB XDNA_OVERLAY_INPUTS CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/overlays/designs/*.py
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cc
    )

    add_custom_command(
        OUTPUT ${XDNA_OVERLAY_BUILT}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/overlays/build-overlays.sh
                ${GGML_XDNA_MLIR_AIE_VENV} ${XDNA_OVERLAY_BUILD_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/overlays/build-overlays.sh ${XDNA_OVERLAY_INPUTS}
        COMMENT "Building XDNA2 NPU overlays with mlir-aie"
        VERBATIM
    )

    if (CMAKE_RUNTIME_OUTPUT_DIRECTORY)
        set(XDNA_PROGRAMS_DIR ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
    else()
        set(XDNA_PROGRAMS_DIR ${CMAKE_BINARY_DIR}/bin)
    endif()

    set(XDNA_OVERLAY_COPIES)
    foreach (overlay_file ${XDNA_OVERLAY_FILES})
        add_custom_command(
            OUTPUT ${XDNA_PROGRAMS_DIR}/${overlay_file}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${XDNA_PROGRAMS_DIR}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${XDNA_OVERLAY_BUILD_DIR}/${overlay_file}
                    ${XDNA_PROGRAMS_DIR}/${overlay_file}
            DEPENDS ${XDNA_OVERLAY_BUILD_DIR}/${overlay_file}
            VERBATIM
        )
        list(APPEND XDNA_OVERLAY_COPIES ${XDNA_PROGRAMS_DIR}/${overlay_file})
        if (GGML_BACKEND_DL AND GGML_BACKEND_DIR)
            install(FILES ${XDNA_OVERLAY_BUILD_DIR}/${overlay_file} DESTINATION ${GGML_BACKEND_DIR})
        else()
            install(FILES ${XDNA_OVERLAY_BUILD_DIR}/${overlay_file} DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif()
    endforeach()

    add_custom_target(ggml-xdna-overlays ALL DEPENDS ${XDNA_OVERLAY_COPIES})
    add_dependencies(ggml-xdna ggml-xdna-overlays)
endif()

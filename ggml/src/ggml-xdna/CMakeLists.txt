if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT GGML_SYSTEM_ARCH STREQUAL "x86")
    message(FATAL_ERROR "GGML_XDNA targets Linux x86_64 only (uses Linux DRM UAPI headers and x86 SIMD intrinsics)")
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

    get_filename_component(XDNA_VENV_DIR "${GGML_XDNA_MLIR_AIE_VENV}" ABSOLUTE)
    find_program(XDNA_VENV_PYTHON NAMES python3 python PATHS "${XDNA_VENV_DIR}/bin" NO_DEFAULT_PATH REQUIRED)

    execute_process(
        COMMAND "${XDNA_VENV_PYTHON}" -B -c "import sysconfig; print(sysconfig.get_path('purelib'), end='')"
        RESULT_VARIABLE XDNA_PYTHON_RES
        OUTPUT_VARIABLE XDNA_SITE_DIR
    )
    set(XDNA_MLIR_AIE_DIR "${XDNA_SITE_DIR}/mlir_aie")
    set(XDNA_PEANO_DIR    "${XDNA_SITE_DIR}/llvm-aie")
    if (NOT XDNA_PYTHON_RES EQUAL 0 OR NOT IS_DIRECTORY "${XDNA_MLIR_AIE_DIR}" OR NOT IS_DIRECTORY "${XDNA_PEANO_DIR}")
        message(FATAL_ERROR "mlir_aie and llvm-aie not found in ${XDNA_VENV_DIR} (checked ${XDNA_SITE_DIR})")
    endif()

    find_program(XDNA_AIECC NAMES aiecc PATHS "${XDNA_VENV_DIR}/bin" "${XDNA_MLIR_AIE_DIR}/bin" NO_DEFAULT_PATH REQUIRED)

    # needed by aiecc
    set(XDNA_AIE_ENV
        "MLIR_AIE_INSTALL_DIR=${XDNA_MLIR_AIE_DIR}"
        "PEANO_INSTALL_DIR=${XDNA_PEANO_DIR}"
        "NPU2=1"
        "PATH=${XDNA_VENV_DIR}/bin:${XDNA_MLIR_AIE_DIR}/bin:$ENV{PATH}"
        "PYTHONPATH=${XDNA_MLIR_AIE_DIR}/python"
        "LD_LIBRARY_PATH=${XDNA_MLIR_AIE_DIR}/lib"
        "PYTHONDONTWRITEBYTECODE=1"
    )

    set(XDNA_OVERLAY_FILES
        xdna2-gemm-bfp16.pdi
        xdna2-gemm-bfp16.manifest
        xdna2-gemv-chain.pdi
        xdna2-gemv-chain.manifest
        xdna2-moe.pdi
        xdna2-moe.manifest
    )

    set(XDNA_DESIGNS_DIR       ${CMAKE_CURRENT_SOURCE_DIR}/overlays/designs)
    set(XDNA_KERNELS_DIR       ${CMAKE_CURRENT_SOURCE_DIR}/kernels)
    set(XDNA_OVERLAY_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/overlays)

    set(XDNA_OVERLAY_BUILT)
    foreach (overlay_file ${XDNA_OVERLAY_FILES})
        list(APPEND XDNA_OVERLAY_BUILT ${XDNA_OVERLAY_BUILD_DIR}/${overlay_file})
    endforeach()

    set(XDNA_PROMPT_WORK  ${XDNA_OVERLAY_BUILD_DIR}/work-prompt)
    set(XDNA_PROMPT_DIR   ${XDNA_PROMPT_WORK}/prompt)
    set(XDNA_PROMPT_BANKS ${XDNA_PROMPT_WORK}/prompt-banks)
    set(XDNA_PROMPT_ENV   ${XDNA_AIE_ENV} "NPU_CACHE_HOME=${XDNA_PROMPT_WORK}/npu-cache" "TMPDIR=${XDNA_PROMPT_WORK}/tmp")

    add_custom_command(
        OUTPUT
            ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemm-bfp16.pdi
            ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemm-bfp16.manifest
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${XDNA_PROMPT_WORK}
        COMMAND ${CMAKE_COMMAND} -E make_directory
                ${XDNA_OVERLAY_BUILD_DIR} ${XDNA_PROMPT_DIR} ${XDNA_PROMPT_BANKS}/prj
                ${XDNA_PROMPT_WORK}/npu-cache ${XDNA_PROMPT_WORK}/tmp
        COMMAND ${CMAKE_COMMAND} -E chdir ${XDNA_PROMPT_DIR}
                ${CMAKE_COMMAND} -E env ${XDNA_PROMPT_ENV}
                ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/bfpmm_resident.py
                --dev npu2 -M 4096 -K 4096 -N 4096 --b-depth 8 --c-type bf16 --kernel s3 --gdn 1 --c-rows 1 --comp-b 1
                --xclbin-path final.xclbin --insts-path insts.bin
        COMMAND ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/core_banks.py
                ${XDNA_PROMPT_DIR}/final.prj/input_with_addresses.mlir
                ${XDNA_PROMPT_BANKS}/banks.mlir
                ${XDNA_PROMPT_BANKS}/prj
        COMMAND ${CMAKE_COMMAND} -E chdir ${XDNA_PROMPT_BANKS}
                ${CMAKE_COMMAND} -E env ${XDNA_PROMPT_ENV}
                ${XDNA_AIECC} --unified --peano=${XDNA_PEANO_DIR} --get-npu-insts --npu-insts-name=insts.bin
                --get-xclbin --xclbin-name=final.xclbin --fold-ddr-addr-offset=false --tmpdir=prj --output-dir=. banks.mlir
        COMMAND ${CMAKE_COMMAND} -E copy ${XDNA_PROMPT_BANKS}/banks.mlir ${XDNA_PROMPT_BANKS}/prj/input_with_addresses.mlir
        COMMAND ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/overlay_manifest.py
                -o ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemm-bfp16.manifest
                ${XDNA_PROMPT_BANKS}/prj columns 64 128 64
        COMMAND ${CMAKE_COMMAND} -E copy ${XDNA_PROMPT_BANKS}/prj/main.pdi ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemm-bfp16.pdi
        DEPENDS
            ${XDNA_DESIGNS_DIR}/bfpmm_resident.py
            ${XDNA_DESIGNS_DIR}/core_banks.py
            ${XDNA_DESIGNS_DIR}/overlay_manifest.py
            ${XDNA_KERNELS_DIR}/xdna2-mm-bfp16-s3.cc
            ${XDNA_KERNELS_DIR}/xdna2-mm-bfp16.cc
            ${XDNA_KERNELS_DIR}/xdna2-gdn-prompt.cc
        COMMENT "Building XDNA2 prompt GEMM/GDN overlay (xdna2-gemm-bfp16)"
        VERBATIM
    )

    set(XDNA_CHAIN_WORK ${XDNA_OVERLAY_BUILD_DIR}/work-chain)
    set(XDNA_CHAIN_DIR  ${XDNA_CHAIN_WORK}/chain)
    set(XDNA_CHAIN_ENV  ${XDNA_AIE_ENV} "NPU_CACHE_HOME=${XDNA_CHAIN_WORK}/npu-cache" "TMPDIR=${XDNA_CHAIN_WORK}/tmp")

    add_custom_command(
        OUTPUT
            ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemv-chain.pdi
            ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemv-chain.manifest
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${XDNA_CHAIN_WORK}
        COMMAND ${CMAKE_COMMAND} -E make_directory
                ${XDNA_OVERLAY_BUILD_DIR} ${XDNA_CHAIN_DIR}
                ${XDNA_CHAIN_WORK}/npu-cache ${XDNA_CHAIN_WORK}/tmp
        COMMAND ${CMAKE_COMMAND} -E chdir ${XDNA_CHAIN_DIR}
                ${CMAKE_COMMAND} -E env ${XDNA_CHAIN_ENV}
                ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/gemv_chain.py
                --dev npu2 --test la --xclbin-path final.xclbin --insts-path insts.bin
        COMMAND ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/gemv_chain_manifest.py
                ${XDNA_CHAIN_DIR}/final.prj
                ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemv-chain.manifest
        COMMAND ${CMAKE_COMMAND} -E copy ${XDNA_CHAIN_DIR}/final.prj/main.pdi ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemv-chain.pdi
        DEPENDS
            ${XDNA_DESIGNS_DIR}/gemv_chain.py
            ${XDNA_DESIGNS_DIR}/gemv_chain_manifest.py
            ${XDNA_KERNELS_DIR}/xdna2-gemv-chain.cc
        COMMENT "Building XDNA2 chained GEMV overlay (xdna2-gemv-chain)"
        VERBATIM
    )

    set(XDNA_MOE_WORK ${XDNA_OVERLAY_BUILD_DIR}/work-moe)
    set(XDNA_MOE_DIR  ${XDNA_MOE_WORK}/moe)
    set(XDNA_MOE_ENV  ${XDNA_AIE_ENV} "NPU_CACHE_HOME=${XDNA_MOE_WORK}/npu-cache" "TMPDIR=${XDNA_MOE_WORK}/tmp")

    add_custom_command(
        OUTPUT
            ${XDNA_OVERLAY_BUILD_DIR}/xdna2-moe.pdi
            ${XDNA_OVERLAY_BUILD_DIR}/xdna2-moe.manifest
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${XDNA_MOE_WORK}
        COMMAND ${CMAKE_COMMAND} -E make_directory
                ${XDNA_OVERLAY_BUILD_DIR} ${XDNA_MOE_DIR}
                ${XDNA_MOE_WORK}/npu-cache ${XDNA_MOE_WORK}/tmp
        COMMAND ${CMAKE_COMMAND} -E chdir ${XDNA_MOE_DIR}
                ${CMAKE_COMMAND} -E env ${XDNA_MOE_ENV}
                ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/moe_experts.py
                --dev npu2 --xclbin-path final.xclbin --insts-path insts.bin
        COMMAND ${XDNA_VENV_PYTHON} -B ${XDNA_DESIGNS_DIR}/moe_manifest.py
                ${XDNA_MOE_DIR}/final.prj
                ${XDNA_OVERLAY_BUILD_DIR}/xdna2-moe.manifest
        COMMAND ${CMAKE_COMMAND} -E copy ${XDNA_MOE_DIR}/final.prj/main.pdi ${XDNA_OVERLAY_BUILD_DIR}/xdna2-moe.pdi
        DEPENDS
            ${XDNA_DESIGNS_DIR}/moe_experts.py
            ${XDNA_DESIGNS_DIR}/moe_manifest.py
            ${XDNA_KERNELS_DIR}/xdna2-moe.cc
        COMMENT "Building XDNA2 Mixture-of-Experts overlay (xdna2-moe)"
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

    # aiecc compiles all 32 AIE2P cores in parallel internally, so serialize the three overlay targets
    add_custom_target(ggml-xdna-overlay-prompt DEPENDS
        ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemm-bfp16.pdi
        ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemm-bfp16.manifest
    )
    add_custom_target(ggml-xdna-overlay-chain DEPENDS
        ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemv-chain.pdi
        ${XDNA_OVERLAY_BUILD_DIR}/xdna2-gemv-chain.manifest
    )
    add_dependencies(ggml-xdna-overlay-chain ggml-xdna-overlay-prompt)

    add_custom_target(ggml-xdna-overlay-moe DEPENDS
        ${XDNA_OVERLAY_BUILD_DIR}/xdna2-moe.pdi
        ${XDNA_OVERLAY_BUILD_DIR}/xdna2-moe.manifest
    )
    add_dependencies(ggml-xdna-overlay-moe ggml-xdna-overlay-chain)

    add_custom_target(ggml-xdna-overlays ALL DEPENDS ${XDNA_OVERLAY_COPIES})
    add_dependencies(ggml-xdna-overlays ggml-xdna-overlay-moe)
    add_dependencies(ggml-xdna ggml-xdna-overlays)
endif()

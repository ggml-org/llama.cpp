if ("cann${CANN_INSTALL_DIR}" STREQUAL "cann" AND DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(CANN_INSTALL_DIR $ENV{ASCEND_TOOLKIT_HOME})
    message(STATUS "CANN: updated CANN_INSTALL_DIR from ASCEND_TOOLKIT_HOME=$ENV{ASCEND_TOOLKIT_HOME}")
endif()

# Auto-detech Soc type and Soc version, if detect failed, will abort build
set(SOC_VERSION "")
function(detect_ascend_soc_type SOC_VERSION)
    execute_process(
        COMMAND bash -c "npu-smi info|awk -F' ' 'NF > 0 && NR==7 {print $3}'"
        OUTPUT_VARIABLE npu_info
        RESULT_VARIABLE npu_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if("${npu_info}" STREQUAL "" OR ${npu_result})
        message(FATAL_ERROR "Auto-detech ascend soc type failed, please specify manually or check ascend device working normally.")
    endif()
    set(${SOC_VERSION} "Ascend${npu_info}" PARENT_SCOPE)
endfunction()

if(NOT SOC_TYPE)
    detect_ascend_soc_type(SOC_VERSION)
    set(SOC_TYPE "${SOC_VERSION}")
    message(STATUS "CANN: SOC_VERSION auto-detected is:${SOC_VERSION}")
endif()

string(TOLOWER ${SOC_TYPE} SOC_VERSION) # SOC_VERSION need lower

# Construct Soc specify compile option: ASCEND_#Soc_Major_SN. Such as ASCEND_910B, ASCEND_310P.
string(REGEX MATCH "[0-9]+[a-zA-Z]" SOC_TYPE_MAJOR_SN "${SOC_VERSION}")
set(SOC_TYPE_COMPILE_OPTION "ASCEND_${SOC_TYPE_MAJOR_SN}")
string(TOUPPER ${SOC_TYPE_COMPILE_OPTION} SOC_TYPE_COMPILE_OPTION)
message(STATUS "CANN: SOC_VERSION =  ${SOC_VERSION}")
option(USE_ACL_GRAPH "Enable CANN graph execution (ACL graph mode)" OFF)
option(GGML_CANN_CUSTOM_KERNELS "Build AscendC custom kernels for the CANN backend" ON)

if(USE_ACL_GRAPH AND (SOC_TYPE_MAJOR_SN STREQUAL "310P" OR SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310P" OR
                     SOC_TYPE_MAJOR_SN STREQUAL "310B" OR SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310B"))
    message(FATAL_ERROR
        "CANN Graph (ACL graph mode) is not supported on 310P/310B devices. "
        "Please build with -DUSE_ACL_GRAPH=OFF or use a supported SOC.")
endif()

if (CANN_INSTALL_DIR)
    # Only Support Linux.
    if (NOT UNIX)
        message(FATAL_ERROR "CANN: CANN toolkit supports unix but not ${CMAKE_SYSTEM_NAME}")
    endif()

    # Supported platforms: x86-64, arm64
    if (CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64" OR CMAKE_SYSTEM_PROCESSOR STREQUAL "amd64")
    else()
        message(FATAL_ERROR "CANN: CANN toolkit supports x86-64 and arm64 but not ${CMAKE_SYSTEM_PROCESSOR}")
    endif()

    # Set header and libs
    set(CANN_INCLUDE_DIRS
        ${CANN_INSTALL_DIR}/include
        ${CANN_INSTALL_DIR}/include/aclnn
        ${CANN_INSTALL_DIR}/acllib/include
    )

    list(APPEND CANN_LIBRARIES
        ascendcl
        nnopbase
        opapi
        acl_op_compiler
    )

    file(GLOB GGML_SOURCES_CANN "*.cpp")

    ggml_add_backend_library(ggml-cann ${GGML_SOURCES_CANN})
    target_link_libraries(ggml-cann PRIVATE ${CANN_LIBRARIES})
    target_include_directories(ggml-cann PRIVATE ${CANN_INCLUDE_DIRS})
    target_link_directories(ggml-cann PRIVATE ${CANN_INSTALL_DIR}/lib64)

    target_compile_definitions(ggml-cann PRIVATE "-D${SOC_TYPE_COMPILE_OPTION}")

    # host side of the custom operators: the regular compiler builds these into ggml-cann, the device kernels in kernels/ are built by AscendC below
    target_sources(ggml-cann PRIVATE kernels/gdn/gdn.cpp)
    target_include_directories(ggml-cann PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

    # AscendC custom kernels: the kernels/ directory is compiled by the AscendC toolchain for SOC_TYPE and linked into ggml-cann.
    # enable_language() must be called in file scope, so this block is not wrapped in a function.
    set(GGML_CANN_ASC_ENABLED OFF)
    if (GGML_CANN_CUSTOM_KERNELS AND (SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_910B" OR
                                      SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310P"))
        if (CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
            set(GGML_CANN_ASC_PLATFORM "aarch64-linux")
        elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64" OR CMAKE_SYSTEM_PROCESSOR STREQUAL "amd64")
            set(GGML_CANN_ASC_PLATFORM "x86_64-linux")
        else()
            message(WARNING "CANN: AscendC custom kernels are not supported on ${CMAKE_SYSTEM_PROCESSOR}")
        endif()
    endif()

    if (DEFINED GGML_CANN_ASC_PLATFORM)
        set(GGML_CANN_ASC_MODULES
            "${CANN_INSTALL_DIR}/${GGML_CANN_ASC_PLATFORM}/tikcpp/ascendc_kernel_cmake/asc_modules")
        if (EXISTS "${GGML_CANN_ASC_MODULES}/FindASC.cmake")
            list(APPEND CMAKE_MODULE_PATH "${GGML_CANN_ASC_MODULES}")

            # the compiler and libs must come from the same CANN installation
            set(ENV{ASCEND_HOME_PATH} "${CANN_INSTALL_DIR}")
            set(ASCEND_CANN_PACKAGE_PATH "${CANN_INSTALL_DIR}")
            set(ASCEND_CANN_PACKAGE_LINUX_PATH "${CANN_INSTALL_DIR}/${GGML_CANN_ASC_PLATFORM}")
            if (SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310P")
                set(CMAKE_ASC_ARCHITECTURES "dav-2002")
            else()
                set(CMAKE_ASC_ARCHITECTURES "dav-2201") # 910B
            endif()
            # some CANN releases ship no archive rule for the ASC language
            set(CMAKE_ASC_CREATE_STATIC_LIBRARY "<CMAKE_AR> qc <TARGET> <LINK_FLAGS> <OBJECTS>")

            find_package(ASC QUIET) # the vendor module defines ascendc_library and does not set ASC_FOUND
            if (COMMAND ascendc_library)
                enable_language(ASC)

                add_subdirectory(kernels)
                target_link_libraries(ggml-cann PRIVATE ggml_cann_kernels)
                target_compile_definitions(ggml-cann PRIVATE GGML_CANN_CUSTOM_KERNELS)
                if (SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310P")
                    # host-side matmul tiling for the chunked GDN kernel (kernels/gdn/gdn.cpp)
                    target_include_directories(ggml-cann PRIVATE ${ASCEND_CANN_PACKAGE_LINUX_PATH}/asc/include)
                    target_link_libraries(ggml-cann PRIVATE tiling_api platform)
                endif()
                if (SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_910B")
                    # host-side matmul tiling for the chunked GDN kernel in kernels/gdn/gdn_chunk_kernel.cpp
                    target_link_libraries(ggml-cann PRIVATE tiling_api platform)
                endif()
                set(GGML_CANN_ASC_ENABLED ON)
            else()
                message(WARNING "CANN: the AscendC toolchain is not usable, AscendC custom kernels disabled")
            endif()
        else()
            message(WARNING "CANN: ${GGML_CANN_ASC_MODULES}/FindASC.cmake not found, AscendC custom kernels disabled")
        endif()
    endif()

    if (GGML_CANN_ASC_ENABLED)
        message(STATUS "CANN: AscendC custom kernels enabled for ${SOC_TYPE}")
    elseif (GGML_CANN_CUSTOM_KERNELS)
        message(STATUS "CANN: AscendC custom kernels are not enabled for ${SOC_TYPE}")
    endif()

    if (USE_ACL_GRAPH)
        target_compile_definitions(ggml-cann PRIVATE USE_ACL_GRAPH)
        message(STATUS "CANN: USE_ACL_GRAPH is enabled.")
    else()
        message(STATUS "CANN: USE_ACL_GRAPH is disabled.")
    endif()

    message(STATUS "CANN: CANN_INCLUDE_DIRS =  ${CANN_INCLUDE_DIRS}")
    message(STATUS "CANN: CANN_LIBRARIES =  ${CANN_LIBRARIES}")
else()
    message(FATAL_ERROR "CANN: Can't find CANN_INSTALL_DIR, did you forget to source set_var.sh?")
endif()

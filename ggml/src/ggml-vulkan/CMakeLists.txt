cmake_minimum_required(VERSION 3.19)
cmake_policy(SET CMP0114 NEW)
cmake_policy(SET CMP0116 NEW)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

find_package(Vulkan COMPONENTS glslc REQUIRED)

if (DEFINED ENV{VULKAN_SDK})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{VULKAN_SDK}")
endif()
find_package(SPIRV-Headers CONFIG REQUIRED)

if (GGML_VULKAN_SPIRV_INCLUDE_DIR)
    set_property(TARGET SPIRV-Headers::SPIRV-Headers PROPERTY
        INTERFACE_INCLUDE_DIRECTORIES "${GGML_VULKAN_SPIRV_INCLUDE_DIR}")
endif()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Parallel build object files
    add_definitions(/MP)
endif()

function(detect_host_compiler)
    if (CMAKE_HOST_SYSTEM_NAME STREQUAL "Windows")
        find_program(HOST_C_COMPILER NAMES cl gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES cl g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    else()
        find_program(HOST_C_COMPILER NAMES gcc clang NO_CMAKE_FIND_ROOT_PATH)
        find_program(HOST_CXX_COMPILER NAMES g++ clang++ NO_CMAKE_FIND_ROOT_PATH)
    endif()
    set(HOST_C_COMPILER "${HOST_C_COMPILER}" PARENT_SCOPE)
    set(HOST_CXX_COMPILER "${HOST_CXX_COMPILER}" PARENT_SCOPE)
endfunction()

# Function to test shader extension support
# Parameters:
#  EXTENSION_NAME - Name of the extension to test (e.g., "GL_EXT_integer_dot_product")
#  TEST_SHADER_FILE - Path to the test shader file
#  RESULT_VARIABLE - Name of the variable to set (ON/OFF) based on test result
function(test_shader_extension_support EXTENSION_NAME TEST_SHADER_FILE RESULT_VARIABLE)
    execute_process(
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} -o - -fshader-stage=compute --target-env=vulkan1.3 "${TEST_SHADER_FILE}"
        OUTPUT_VARIABLE glslc_output
        ERROR_VARIABLE glslc_error
    )

    if (${glslc_error} MATCHES ".*extension not supported: ${EXTENSION_NAME}.*")
        message(STATUS "${EXTENSION_NAME} not supported by glslc")
        set(${RESULT_VARIABLE} OFF PARENT_SCOPE)
    else()
        message(STATUS "${EXTENSION_NAME} supported by glslc")
        set(${RESULT_VARIABLE} ON PARENT_SCOPE)
        add_compile_definitions(${RESULT_VARIABLE})

        # Ensure the extension support is forwarded to vulkan-shaders-gen
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -D${RESULT_VARIABLE}=ON)
        set(VULKAN_SHADER_GEN_CMAKE_ARGS "${VULKAN_SHADER_GEN_CMAKE_ARGS}" PARENT_SCOPE)
    endif()
endfunction()

if (Vulkan_FOUND)
    message(STATUS "Vulkan found")

    ggml_add_backend_library(ggml-vulkan
                             ggml-vulkan.cpp
                             ../../include/ggml-vulkan.h
                             ggml-vulkan-types.h
                             ggml-vulkan-push-constants.h
                             ggml-vulkan-common.h
                             ggml-vulkan-buffers.cpp
                             ggml-vulkan-comm.cpp
                             ggml-vulkan-debug.cpp
                            )

    # hide symbols, so dlclosed duplicate copies cannot interpose them
    set_target_properties(ggml-vulkan PROPERTIES
                          CXX_VISIBILITY_PRESET hidden
                          VISIBILITY_INLINES_HIDDEN ON)

    set(VULKAN_SHADER_GEN_CMAKE_ARGS "")

    # Test all shader extensions
    test_shader_extension_support(
        "GL_KHR_cooperative_matrix"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat.comp"
        "GGML_VULKAN_COOPMAT_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_NV_cooperative_matrix2"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2.comp"
        "GGML_VULKAN_COOPMAT2_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_NV_cooperative_matrix_decode_vector"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat2_decode_vector.comp"
        "GGML_VULKAN_COOPMAT2_DECODE_VECTOR_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_cooperative_matrix_maintenance1"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/coopmat_maintenance1.comp"
        "GGML_VULKAN_COOPMAT_MAINTENANCE1_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_integer_dot_product"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/integer_dot.comp"
        "GGML_VULKAN_INTEGER_DOT_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_bfloat16"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/bfloat16.comp"
        "GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_float_e2m1"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/float_e2m1.comp"
        "GGML_VULKAN_FLOAT_E2M1_GLSLC_SUPPORT"
    )

    test_shader_extension_support(
        "GL_EXT_float_e4m3"
        "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders/feature-tests/float_e4m3.comp"
        "GGML_VULKAN_FLOAT_E4M3_GLSLC_SUPPORT"
    )

    target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan SPIRV-Headers::SPIRV-Headers)
    target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

    # Runtime shader generation: generated epilogue code is spliced into the existing shaders and
    # compiled with glslang (see ggml-vulkan-codegen.cpp). It needs glslang and the SPIRV-Tools
    # optimizer, as in the Vulkan SDK. If they aren't found, the backend is built without it.
    set(_ggml_vk_source_info_arg "")
    set(_ggml_vk_codegen OFF)
    if (GGML_VULKAN_CODEGEN)
        get_filename_component(_ggml_vk_sdk_lib_dir ${Vulkan_LIBRARY} DIRECTORY)
        set(_ggml_vk_codegen_libs "")
        set(_ggml_vk_codegen_missing "")
        foreach (lib glslang glslang-default-resource-limits SPIRV-Tools-opt SPIRV-Tools)
            find_library(GGML_VULKAN_CODEGEN_${lib}_LIBRARY NAMES ${lib} HINTS ${_ggml_vk_sdk_lib_dir})
            if (NOT GGML_VULKAN_CODEGEN_${lib}_LIBRARY)
                list(APPEND _ggml_vk_codegen_missing ${lib})
                continue()
            endif()
            # The Vulkan SDK for Windows also has debug builds of these (e.g. glslangd), which MSVC
            # debug builds need.
            find_library(GGML_VULKAN_CODEGEN_${lib}_DEBUG_LIBRARY NAMES ${lib}d HINTS ${_ggml_vk_sdk_lib_dir})
            if (MSVC AND GGML_VULKAN_CODEGEN_${lib}_DEBUG_LIBRARY)
                list(APPEND _ggml_vk_codegen_libs optimized ${GGML_VULKAN_CODEGEN_${lib}_LIBRARY} debug ${GGML_VULKAN_CODEGEN_${lib}_DEBUG_LIBRARY})
            else()
                list(APPEND _ggml_vk_codegen_libs ${GGML_VULKAN_CODEGEN_${lib}_LIBRARY})
            endif()
        endforeach()
        find_path(GGML_VULKAN_CODEGEN_GLSLANG_INCLUDE_DIR glslang/Include/glslang_c_interface.h HINTS ${Vulkan_INCLUDE_DIRS})
        find_path(GGML_VULKAN_CODEGEN_SPIRV_TOOLS_INCLUDE_DIR spirv-tools/optimizer.hpp HINTS ${Vulkan_INCLUDE_DIRS})
        if (NOT GGML_VULKAN_CODEGEN_GLSLANG_INCLUDE_DIR)
            list(APPEND _ggml_vk_codegen_missing "glslang headers")
        endif()
        if (NOT GGML_VULKAN_CODEGEN_SPIRV_TOOLS_INCLUDE_DIR)
            list(APPEND _ggml_vk_codegen_missing "SPIRV-Tools headers")
        endif()
        if (_ggml_vk_codegen_missing)
            message(WARNING "Vulkan runtime shader generation (GGML_VULKAN_CODEGEN) is disabled, not found: ${_ggml_vk_codegen_missing}")
        else()
            set(_ggml_vk_codegen ON)
            target_link_libraries(ggml-vulkan PRIVATE ${_ggml_vk_codegen_libs})
            target_include_directories(ggml-vulkan PRIVATE ${GGML_VULKAN_CODEGEN_GLSLANG_INCLUDE_DIR} ${GGML_VULKAN_CODEGEN_SPIRV_TOOLS_INCLUDE_DIR})
            target_sources(ggml-vulkan PRIVATE ggml-vulkan-codegen.cpp ggml-vulkan-codegen.h)
            target_compile_definitions(ggml-vulkan PRIVATE GGML_VULKAN_CODEGEN)
            set(_ggml_vk_source_info_arg --source-info)
        endif()
    endif()

    # Workaround to the "can't dereference invalidated vector iterator" bug in clang-cl debug build
    # Possibly relevant: https://stackoverflow.com/questions/74748276/visual-studio-no-displays-the-correct-length-of-stdvector
    if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_definitions(_ITERATOR_DEBUG_LEVEL=0)
    endif()

    if (GGML_VULKAN_CHECK_RESULTS)
        add_compile_definitions(GGML_VULKAN_CHECK_RESULTS)
        # the result-checking path computes a CPU reference graph via
        # ggml_graph_compute_with_ctx(), which is defined in ggml-cpu
        target_link_libraries(ggml-vulkan PRIVATE ggml-cpu)
    endif()

    if (GGML_VULKAN_DEBUG)
        add_compile_definitions(GGML_VULKAN_DEBUG)
    endif()

    if (GGML_VULKAN_MEMORY_DEBUG)
        add_compile_definitions(GGML_VULKAN_MEMORY_DEBUG)
    endif()

    if (GGML_VULKAN_SHADER_DEBUG_INFO)
        add_compile_definitions(GGML_VULKAN_SHADER_DEBUG_INFO)
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DGGML_VULKAN_SHADER_DEBUG_INFO=ON)
    endif()

    if (GGML_VULKAN_VALIDATE)
        add_compile_definitions(GGML_VULKAN_VALIDATE)
    endif()

    if (GGML_VULKAN_RUN_TESTS)
        add_compile_definitions(GGML_VULKAN_RUN_TESTS)
        # the test path also calls ggml_graph_compute_with_ctx() (ggml-cpu)
        target_link_libraries(ggml-vulkan PRIVATE ggml-cpu)
    endif()

    # Set up toolchain for host compilation whether cross-compiling or not
    if (CMAKE_CROSSCOMPILING)
        if (GGML_VULKAN_SHADERS_GEN_TOOLCHAIN)
            set(HOST_CMAKE_TOOLCHAIN_FILE ${GGML_VULKAN_SHADERS_GEN_TOOLCHAIN})
        else()
            detect_host_compiler()
            if (NOT HOST_C_COMPILER OR NOT HOST_CXX_COMPILER)
                message(FATAL_ERROR "Host compiler not found")
            else()
                message(STATUS "Host compiler: ${HOST_C_COMPILER} ${HOST_CXX_COMPILER}")
            endif()
            configure_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/host-toolchain.cmake.in ${CMAKE_BINARY_DIR}/host-toolchain.cmake @ONLY)
            set(HOST_CMAKE_TOOLCHAIN_FILE ${CMAKE_BINARY_DIR}/host-toolchain.cmake)
        endif()
    else()
        # For non-cross-compiling, use empty toolchain (use host compiler)
        set(HOST_CMAKE_TOOLCHAIN_FILE "")
    endif()

    include(ExternalProject)

    if (CMAKE_CROSSCOMPILING)
        list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=${HOST_CMAKE_TOOLCHAIN_FILE})
        message(STATUS "vulkan-shaders-gen toolchain file: ${HOST_CMAKE_TOOLCHAIN_FILE}")
    endif()

    ExternalProject_Add(
        vulkan-shaders-gen
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders
        CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/$<CONFIG>
                   -DCMAKE_INSTALL_BINDIR=.
                   -DCMAKE_BUILD_TYPE=$<CONFIG>
                   ${VULKAN_SHADER_GEN_CMAKE_ARGS}

        BUILD_COMMAND ${CMAKE_COMMAND} --build . --config $<CONFIG>
        BUILD_ALWAYS  TRUE

        # NOTE: When DESTDIR is set using Makefile generators and
        # "make install" triggers the build step, vulkan-shaders-gen
        # would be installed into the DESTDIR prefix, so it is unset
        # to ensure that does not happen.

        INSTALL_COMMAND ${CMAKE_COMMAND} -E env --unset=DESTDIR
                        ${CMAKE_COMMAND} --install . --config $<CONFIG>
    )

    set (_ggml_vk_host_suffix $<IF:$<STREQUAL:${CMAKE_HOST_SYSTEM_NAME},Windows>,.exe,>)
    set (_ggml_vk_genshaders_dir "${CMAKE_BINARY_DIR}/$<CONFIG>")
    set (_ggml_vk_genshaders_cmd "${_ggml_vk_genshaders_dir}/vulkan-shaders-gen${_ggml_vk_host_suffix}")
    set (_ggml_vk_header     "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shaders.hpp")
    set (_ggml_vk_input_dir  "${CMAKE_CURRENT_SOURCE_DIR}/vulkan-shaders")
    set (_ggml_vk_output_dir "${CMAKE_CURRENT_BINARY_DIR}/vulkan-shaders.spv")
    set (_ggml_vk_generated_shader_files ${_ggml_vk_header})

    file(GLOB _ggml_vk_shader_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.comp")
    set_source_files_properties(${_ggml_vk_shader_files} PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(ggml-vulkan PRIVATE ${_ggml_vk_shader_files})

    # Because external projects do not provide source-level tracking,
    # the vulkan-shaders-gen sources need to be explicitly added to
    # ensure that changes will cascade into shader re-generation.

    file(GLOB _ggml_vk_shaders_gen_sources
              CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.cpp"
                                "${_ggml_vk_input_dir}/*.h")

    add_custom_command(
        OUTPUT ${_ggml_vk_header}
        COMMAND ${_ggml_vk_genshaders_cmd}
            --output-dir ${_ggml_vk_output_dir}
            --target-hpp ${_ggml_vk_header}
        DEPENDS ${_ggml_vk_shaders_gen_sources}
                vulkan-shaders-gen
        COMMENT "Generate vulkan shaders header"
    )
    target_sources(ggml-vulkan PRIVATE ${_ggml_vk_header})

    foreach (file_full ${_ggml_vk_shader_files})
        get_filename_component(file ${file_full} NAME)
        set (_ggml_vk_target_cpp "${CMAKE_CURRENT_BINARY_DIR}/${file}.cpp")

        add_custom_command(
            OUTPUT  ${_ggml_vk_target_cpp}
            DEPFILE ${_ggml_vk_target_cpp}.d
            COMMAND ${_ggml_vk_genshaders_cmd}
                --glslc      ${Vulkan_GLSLC_EXECUTABLE}
                --source     ${file_full}
                --output-dir ${_ggml_vk_output_dir}
                --target-hpp ${_ggml_vk_header}
                --target-cpp ${_ggml_vk_target_cpp}
                ${_ggml_vk_source_info_arg}
            DEPENDS ${file_full}
                    ${_ggml_vk_shaders_gen_sources}
                    vulkan-shaders-gen
            COMMENT "Generate vulkan shaders for ${file}"
        )
        target_sources(ggml-vulkan PRIVATE ${_ggml_vk_target_cpp})
        list(APPEND _ggml_vk_generated_shader_files ${_ggml_vk_target_cpp})
    endforeach()

    if (_ggml_vk_codegen)
        # embed the shader sources, so shader variants can be recompiled with generated code
        set (_ggml_vk_sources_cpp "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-sources.cpp")
        file(GLOB _ggml_vk_shader_text_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.comp" "${_ggml_vk_input_dir}/*.glsl")
        add_custom_command(
            OUTPUT ${_ggml_vk_sources_cpp}
            COMMAND ${CMAKE_COMMAND} -DINPUT_DIR=${_ggml_vk_input_dir} -DOUTPUT=${_ggml_vk_sources_cpp}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
            DEPENDS ${_ggml_vk_shader_text_files} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
            COMMENT "Embed vulkan shader sources"
        )
        target_sources(ggml-vulkan PRIVATE ${_ggml_vk_sources_cpp})
        list(APPEND _ggml_vk_generated_shader_files ${_ggml_vk_sources_cpp})
    endif()

    source_group("Vulkan shaders" FILES ${_ggml_vk_shader_files})
    source_group("Generated Vulkan shaders" FILES ${_ggml_vk_generated_shader_files})
else()
    message(WARNING "Vulkan not found")
endif()

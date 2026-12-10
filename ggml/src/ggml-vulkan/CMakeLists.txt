cmake_minimum_required(VERSION 3.19)
cmake_policy(SET CMP0114 NEW)
cmake_policy(SET CMP0116 NEW)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

# Set all three paths to use a custom Shaderc build, including an uninstalled build tree.
set(GGML_VULKAN_SHADERC_GLSLC       "" CACHE FILEPATH "Host glslc from the custom Shaderc build")
set(GGML_VULKAN_SHADERC_LIBRARY     "" CACHE FILEPATH "Target library from the custom Shaderc build")
set(GGML_VULKAN_SHADERC_INCLUDE_DIR "" CACHE PATH     "Include directory from the custom Shaderc build")
if (GGML_VULKAN_CODEGEN AND (GGML_VULKAN_SHADERC_GLSLC OR GGML_VULKAN_SHADERC_LIBRARY OR GGML_VULKAN_SHADERC_INCLUDE_DIR))
    if (NOT EXISTS "${GGML_VULKAN_SHADERC_GLSLC}" OR NOT EXISTS "${GGML_VULKAN_SHADERC_LIBRARY}" OR
        NOT EXISTS "${GGML_VULKAN_SHADERC_INCLUDE_DIR}/shaderc/shaderc.hpp")
        message(FATAL_ERROR "Custom Shaderc requires GGML_VULKAN_SHADERC_GLSLC, GGML_VULKAN_SHADERC_LIBRARY and GGML_VULKAN_SHADERC_INCLUDE_DIR from the same build")
    endif()
    execute_process(COMMAND "${GGML_VULKAN_SHADERC_GLSLC}" --version RESULT_VARIABLE _ggml_vk_glslc_status OUTPUT_QUIET ERROR_QUIET)
    if (NOT _ggml_vk_glslc_status STREQUAL "0")
        message(FATAL_ERROR "Cannot run the custom glslc on the build host: ${GGML_VULKAN_SHADERC_GLSLC}")
    endif()
    set(Vulkan_GLSLC_EXECUTABLE "${GGML_VULKAN_SHADERC_GLSLC}")
endif()

# Prefer the toolchain headers before FindVulkan adds the SDK include directory.
find_path(Vulkan_INCLUDE_DIR vulkan/vulkan.h HINTS ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
find_package(Vulkan COMPONENTS glslc REQUIRED)
find_package(SPIRV-Headers CONFIG REQUIRED PATHS "$ENV{VULKAN_SDK}")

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
        COMMAND "${_ggml_vk_glslc}" -o - -fshader-stage=compute --target-env=vulkan1.3 "${TEST_SHADER_FILE}"
        RESULT_VARIABLE glslc_status
        OUTPUT_QUIET ERROR_QUIET
    )
    if (glslc_status STREQUAL "0")
        message(STATUS "${EXTENSION_NAME} supported by glslc")
        set(supported ON)
        add_compile_definitions(${RESULT_VARIABLE})
    else()
        message(STATUS "${EXTENSION_NAME} not supported by glslc")
        set(supported OFF)
    endif()
    set(${RESULT_VARIABLE} ${supported} PARENT_SCOPE)
    list(APPEND VULKAN_SHADER_GEN_CMAKE_ARGS -D${RESULT_VARIABLE}=${supported})
    set(VULKAN_SHADER_GEN_CMAKE_ARGS "${VULKAN_SHADER_GEN_CMAKE_ARGS}" PARENT_SCOPE)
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

    set(_ggml_vk_glslc "${Vulkan_GLSLC_EXECUTABLE}")
    set(_ggml_vk_source_info_arg "")
    set(_ggml_vk_codegen OFF)
    if (GGML_VULKAN_CODEGEN)
        function(ggml_vk_use_shaderc glslc includes libs)
            if (NOT EXISTS "${glslc}" OR NOT EXISTS "${includes}/shaderc/shaderc.hpp" OR NOT libs)
                return()
            endif()

            # Some distributions ship shaderc_combined without its dependencies. Link an executable to check.
            include(CheckCXXSourceCompiles)
            set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
            set(CMAKE_REQUIRED_LIBRARIES "${libs}")
            set(CMAKE_REQUIRED_INCLUDES "${includes}")
            unset(_ggml_vk_shaderc_links CACHE)
            check_cxx_source_compiles("#include <shaderc/shaderc.hpp>
                int main() { shaderc::Compiler compiler; }" _ggml_vk_shaderc_links)
            if (_ggml_vk_shaderc_links)
                target_include_directories(ggml-vulkan PRIVATE "${includes}")
                target_link_libraries(ggml-vulkan PRIVATE ${libs})
                set(_ggml_vk_glslc "${glslc}" PARENT_SCOPE)
                set(_ggml_vk_codegen ON PARENT_SCOPE)
                message(STATUS "Vulkan shader codegen: ${glslc} with ${libs}")
            endif()
        endfunction()

        get_filename_component(_ggml_vk_sdk_glslc "${Vulkan_GLSLC_EXECUTABLE}" REALPATH)
        get_filename_component(_ggml_vk_bin "${_ggml_vk_sdk_glslc}" DIRECTORY)
        get_filename_component(_ggml_vk_prefix "${_ggml_vk_bin}" DIRECTORY)
        get_filename_component(_ggml_vk_sdk "$ENV{VULKAN_SDK}" REALPATH)
        # A cross-build can use an SDK that supplies both the host glslc and a linkable target archive.
        if (GGML_VULKAN_SHADERC_LIBRARY)
            ggml_vk_use_shaderc("${GGML_VULKAN_SHADERC_GLSLC}" "${GGML_VULKAN_SHADERC_INCLUDE_DIR}" "${GGML_VULKAN_SHADERC_LIBRARY};Threads::Threads")
            if (NOT _ggml_vk_codegen)
                message(FATAL_ERROR "Cannot link the custom Shaderc library for the target: ${GGML_VULKAN_SHADERC_LIBRARY}")
            endif()
        elseif (NOT MINGW AND (NOT CMAKE_CROSSCOMPILING OR _ggml_vk_prefix STREQUAL _ggml_vk_sdk))
            set(_ggml_vk_libdirs "${_ggml_vk_prefix}/lib/${CMAKE_LIBRARY_ARCHITECTURE}" "${_ggml_vk_prefix}/lib" "${_ggml_vk_prefix}/lib64")
            if (WIN32 AND GGML_SYSTEM_ARCH STREQUAL "ARM" AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND IS_DIRECTORY "${_ggml_vk_prefix}/Lib-ARM64")
                set(_ggml_vk_libdirs "${_ggml_vk_prefix}/Lib-ARM64")
            endif()
            unset(_ggml_vk_sdk_shaderc_LIBRARY_RELEASE CACHE)
            unset(_ggml_vk_sdk_shaderc_LIBRARY_DEBUG CACHE)
            find_library(_ggml_vk_sdk_shaderc_LIBRARY_RELEASE NAMES shaderc_combined  PATHS ${_ggml_vk_libdirs} NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
            find_library(_ggml_vk_sdk_shaderc_LIBRARY_DEBUG   NAMES shaderc_combinedd PATHS ${_ggml_vk_libdirs} NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
            include(SelectLibraryConfigurations)
            select_library_configurations(_ggml_vk_sdk_shaderc)
            if (_ggml_vk_sdk_shaderc_LIBRARY)
                ggml_vk_use_shaderc("${_ggml_vk_sdk_glslc}" "${_ggml_vk_prefix}/include" "${_ggml_vk_sdk_shaderc_LIBRARY};Threads::Threads")
            endif()
        endif()

        if (NOT _ggml_vk_codegen AND NOT CMAKE_CROSSCOMPILING)
            # Take the compiler and library from the same target package (including MSYS2).
            find_package(PkgConfig QUIET)
            if (PkgConfig_FOUND)
                pkg_check_modules(SHADERC QUIET shaderc)
                if (SHADERC_FOUND)
                    unset(_ggml_vk_package_lib CACHE)
                    find_library(_ggml_vk_package_lib NAMES ${SHADERC_LIBRARIES} PATHS "${SHADERC_LIBDIR}" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
                    get_filename_component(_ggml_vk_package_glslc "${SHADERC_PREFIX}/bin/glslc${CMAKE_EXECUTABLE_SUFFIX}" REALPATH)
                    ggml_vk_use_shaderc("${_ggml_vk_package_glslc}" "${SHADERC_INCLUDEDIR}" "${_ggml_vk_package_lib}")
                endif()
            endif()
        endif()
        if (_ggml_vk_codegen)
            target_sources(ggml-vulkan PRIVATE ggml-vulkan-codegen.cpp ggml-vulkan-codegen.h)
            target_compile_definitions(ggml-vulkan PRIVATE GGML_VULKAN_CODEGEN)
            set(_ggml_vk_source_info_arg --source-info)
        else()
            message(WARNING "Vulkan runtime shader generation (GGML_VULKAN_CODEGEN) is disabled: no matching host glslc and target Shaderc library found")
        endif()
    endif()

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
                --glslc      ${_ggml_vk_glslc}
                --source     ${file_full}
                --output-dir ${_ggml_vk_output_dir}
                --target-hpp ${_ggml_vk_header}
                --target-cpp ${_ggml_vk_target_cpp}
                ${_ggml_vk_source_info_arg}
            DEPENDS ${file_full} "${_ggml_vk_glslc}"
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

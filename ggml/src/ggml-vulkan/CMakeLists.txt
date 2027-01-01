cmake_minimum_required(VERSION 3.22.1)
if (POLICY CMP0147)
    # Parallel build custom build steps
    cmake_policy(SET CMP0147 NEW)
endif()

if (GGML_STATIC AND GGML_VULKAN_SHADERC_SHARED AND UNIX AND NOT APPLE AND NOT CYGWIN)
    message(FATAL_ERROR "GGML_STATIC uses -static and cannot link a shared Shaderc wrapper. Disable GGML_VULKAN_SHADERC_SHARED or GGML_STATIC.")
endif()

find_package(Vulkan REQUIRED)
# clang-cl's checked STL iterators break the Vulkan backend in Debug builds.
# Set the flag here so the separately built Shaderc library uses the same STL ABI.
if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    string(APPEND CMAKE_CXX_FLAGS " -D_ITERATOR_DEBUG_LEVEL=0")
endif()

include(cmake/shaderc.cmake)
ggml_vk_add_shaderc()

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

ggml_add_backend_library(ggml-vulkan
                         ggml-vulkan.cpp
                         ../../include/ggml-vulkan.h
                         ggml-vulkan-types.h
                         ggml-vulkan-push-constants.h
                         ggml-vulkan-common.h
                         ggml-vulkan-codegen.h
                         ggml-vulkan-codegen.cpp
                         ggml-vulkan-buffers.cpp
                         ggml-vulkan-comm.cpp
                         ggml-vulkan-debug.cpp
                         ggml-vulkan-internal-ops.cpp
                        )

# hide symbols, so dlclosed duplicate copies cannot interpose them
set_target_properties(ggml-vulkan PROPERTIES
                      CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)

target_link_libraries(ggml-vulkan PRIVATE Vulkan::Vulkan)
target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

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
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen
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

file(GLOB _ggml_vk_shader_files CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.comp")
set_source_files_properties(${_ggml_vk_shader_files} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-vulkan PRIVATE ${_ggml_vk_shader_files})

# Because external projects do not provide source-level tracking,
# the vulkan-shaders-gen sources need to be explicitly added to
# ensure that changes will cascade into shader re-generation.

file(GLOB _ggml_vk_shaders_gen_sources
          CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.cpp"
                            "${_ggml_vk_input_dir}/*.h")

set(variants "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-variants.cpp")
add_custom_command(
    OUTPUT ${_ggml_vk_header} ${variants}
    COMMAND ${_ggml_vk_genshaders_cmd} ${_ggml_vk_header} ${variants}
    DEPENDS ${_ggml_vk_shaders_gen_sources} vulkan-shaders-gen
    COMMENT "Generate Vulkan shader variant definitions"
    VERBATIM)

set(sources "${CMAKE_CURRENT_BINARY_DIR}/ggml-vulkan-shader-sources.cpp")
file(GLOB includes CONFIGURE_DEPENDS "${_ggml_vk_input_dir}/*.glsl")
add_custom_command(
    OUTPUT ${sources}
    COMMAND ${CMAKE_COMMAND} -DINPUT_DIR=${_ggml_vk_input_dir} -DOUTPUT=${sources}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    DEPENDS ${_ggml_vk_shader_files} ${includes} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-shader-sources.cmake
    COMMENT "Embed Vulkan shader sources"
    VERBATIM)

# Compile a test shader that requires every extension used by the Vulkan shaders.
# Shader edits trigger a rescan. The probe source changes only when the extension list changes.
if (CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
    message(WARNING "Skipping Vulkan shaderc feature check because no cross-compiling emulator is configured")
else()
    set(probe_dir "${CMAKE_CURRENT_BINARY_DIR}/shaderc-test/$<CONFIG>")
    set(probe_inputs "${CMAKE_CURRENT_BINARY_DIR}/shaderc-test-inputs.txt")
    set(probe_generator "${CMAKE_CURRENT_SOURCE_DIR}/cmake/generate-shaderc-test.cmake")
    # Changes to the list itself must also trigger a scan, including when a shader is removed.
    string(JOIN "\n" input_list ${_ggml_vk_shader_files} ${includes})
    file(CONFIGURE OUTPUT "${probe_inputs}" CONTENT "${input_list}" @ONLY)

    add_custom_command(OUTPUT "${probe_dir}/scan.stamp"
        BYPRODUCTS "${probe_dir}/test-shaderc.cpp"
        COMMAND ${CMAKE_COMMAND} "-Dinputs=${probe_inputs}" "-Doutput=${probe_dir}/test-shaderc.cpp" -P "${probe_generator}"
        COMMAND ${CMAKE_COMMAND} -E touch "${probe_dir}/scan.stamp"
        DEPENDS ${_ggml_vk_shader_files} ${includes} "${probe_inputs}" "${probe_generator}" cmake/test-shaderc.cpp.in
        COMMENT "Scanning Vulkan shader extensions" VERBATIM)
    add_custom_target(ggml-vulkan-scan-extensions DEPENDS "${probe_dir}/scan.stamp")
    add_executable(ggml-vulkan-test-shaderc EXCLUDE_FROM_ALL "${probe_dir}/test-shaderc.cpp")
    add_dependencies(ggml-vulkan-test-shaderc ggml-vulkan-scan-extensions)
    target_link_libraries(ggml-vulkan-test-shaderc PRIVATE ggml-vulkan::shaderc)

    add_custom_command(OUTPUT "${probe_dir}/passed.stamp"
        COMMAND ggml-vulkan-test-shaderc
        COMMAND ${CMAKE_COMMAND} -E touch "${probe_dir}/passed.stamp"
        DEPENDS ggml-vulkan-test-shaderc
        COMMENT "Checking Vulkan shader extensions with shaderc" VERBATIM)
    add_custom_target(ggml-vulkan-check-shaderc DEPENDS "${probe_dir}/passed.stamp")
    add_dependencies(ggml-vulkan ggml-vulkan-check-shaderc)
endif()

target_sources(ggml-vulkan PRIVATE ${_ggml_vk_header} ${variants})
target_include_directories(ggml-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
source_group("Generated Vulkan shaders" FILES ${_ggml_vk_header} ${variants} ${sources})

if (GGML_VULKAN_SHADERC_SHARED)
    # A shared library exports only ggml_vk_compile_shader_variant, so the Shaderc, glslang and SPIRV-Tools symbols cannot clash with other copies in a static link.
    add_library(ggml-vulkan-shaderc SHARED ggml-vulkan-shaderc.cpp ${sources})
    target_compile_definitions(ggml-vulkan-shaderc PRIVATE GGML_VK_SHADERC_BUILD PUBLIC GGML_VK_SHADERC_SHARED)
    set_target_properties(ggml-vulkan-shaderc PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    if (APPLE)
        target_link_options(ggml-vulkan-shaderc PRIVATE "LINKER:-exported_symbol,_ggml_vk_compile_shader_variant")
    elseif (CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF")
        set(exports "${CMAKE_CURRENT_SOURCE_DIR}/cmake/shaderc.exports")
        target_link_options(ggml-vulkan-shaderc PRIVATE "LINKER:--version-script=${exports}")
        set_property(TARGET ggml-vulkan-shaderc APPEND PROPERTY LINK_DEPENDS "${exports}")
    endif()
    target_link_libraries(ggml-vulkan-shaderc PRIVATE ggml-vulkan::shaderc)
    target_link_libraries(ggml-vulkan PRIVATE ggml-vulkan-shaderc)
    install(TARGETS ggml-vulkan-shaderc EXPORT ggml-vulkan-shaderc-targets)
    install(EXPORT ggml-vulkan-shaderc-targets NAMESPACE ggml:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ggml)
else()
    target_sources(ggml-vulkan PRIVATE ggml-vulkan-shaderc.cpp ${sources})
    target_link_libraries(ggml-vulkan PRIVATE ggml-vulkan::shaderc)
endif()

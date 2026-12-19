cmake_minimum_required(VERSION 3.21) # DEPFILE for all generators

if (NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "GGML_MACUDA requires macOS")
endif()

set(MACUDA_ROOT "$ENV{MACUDA_ROOT}" CACHE PATH "macuda source directory")
if (NOT MACUDA_ROOT)
    message(FATAL_ERROR "Set MACUDA_ROOT to the macuda source directory")
endif()

set(tinycc "${MACUDA_ROOT}/cuda-shim/build/tinycc")
set(shim "${MACUDA_ROOT}/cuda-shim/build/shim")
if (NOT CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES MATCHES "^120a?$")
    set(arch 120a)
elseif (CMAKE_CUDA_ARCHITECTURES MATCHES "^(86|89)$")
    set(arch "${CMAKE_CUDA_ARCHITECTURES}")
    string(APPEND shim "-sm_${arch}")
else()
    message(FATAL_ERROR "macuda requires a single CUDA architecture (86, 89 or 120a)")
endif()

find_library(MACUDA_LLVM_DEMANGLE LLVMDemangle HINTS ENV HOMEBREW_PREFIX PATH_SUFFIXES opt/llvm/lib REQUIRED)
set(MACUDA_LIBRARIES "${shim}/libtinycudart.a" "${shim}/libtinycublas.a" "${shim}/nv/libtinynv.a"
                     "${MACUDA_LLVM_DEMANGLE}" CACHE INTERNAL "macuda link dependencies")
foreach (path IN ITEMS "${tinycc}" "${MACUDA_ROOT}/cuda-shim/cuda-13/include/cuda_runtime.h" ${MACUDA_LIBRARIES})
    if (NOT EXISTS "${path}")
        message(FATAL_ERROR "Missing ${path}. Set MACUDA_ROOT and run macuda's deps and shim steps first.")
    endif()
endforeach()

# Match the host's CUB namespace to the kernels compiled by nvcc.
string(REGEX REPLACE "a$" "" cc "${arch}")
set(host_flags "$ENV{TINYCC_HOST_OPT}")
if (NOT host_flags)
    set(host_flags -O2)
endif()
string(APPEND host_flags " -D__CUDA_ARCH_LIST__=${cc}0")

set(flags -DGGML_USE_MACUDA -DGGML_CUDA_NO_VMM -DGGML_CUDA_FORCE_MMQ -DNDEBUG)
if (BUILD_SHARED_LIBS)
    list(APPEND flags -DGGML_SHARED -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD)
endif()
if (GGML_BACKEND_DL)
    list(APPEND flags -DGGML_BACKEND_DL)
endif()
if (NOT GGML_CUDA_FA)
    list(APPEND flags -DGGML_CUDA_NO_FA)
endif()

set(objects "")
foreach (src IN LISTS GGML_SOURCES_CUDA)
    get_filename_component(name "${src}" NAME)
    get_property(defs SOURCE "${src}" PROPERTY COMPILE_DEFINITIONS)
    list(TRANSFORM defs PREPEND "-D")
    add_custom_command(
        OUTPUT "${name}.o"
        COMMAND ${CMAKE_COMMAND} -E env "TINYCC_GGML_MAC=${PROJECT_SOURCE_DIR}" "TINYCC_ARCH=sm_${arch}"
                "TINYCC_HOST_OPT=${host_flags} -MMD -MF ${name}.d" TINYCC_REUSE_FATBIN=0
                "${tinycc}" "${src}" -o "${name}.o" ${flags} ${defs}
                "-I${PROJECT_SOURCE_DIR}/include" "-I${PROJECT_SOURCE_DIR}/src" "-I${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS "${src}" "${tinycc}"
        DEPFILE "${name}.d"
        VERBATIM)
    list(APPEND objects "${CMAKE_CURRENT_BINARY_DIR}/${name}.o")
endforeach()

ggml_add_backend_library(ggml-cuda ${objects})
set_target_properties(ggml-cuda PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(ggml-cuda PRIVATE ${MACUDA_LIBRARIES})

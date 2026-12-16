cmake_minimum_required(VERSION 3.18)

if (POLICY CMP0116)
    cmake_policy(SET CMP0116 NEW)
endif()

if (NOT DEFINED PPU_SDK)
    if (DEFINED ENV{PPU_SDK})
        set(PPU_SDK "$ENV{PPU_SDK}")
    else()
        message(FATAL_ERROR "PPU_SDK must point to an hggcrt3 SDK")
    endif()
endif()

get_filename_component(PPU_SDK "${PPU_SDK}" ABSOLUTE)
set(PPU_INCLUDE_DIR "${PPU_SDK}/include")
set(PPU_TARGET_INCLUDE_DIR "${PPU_SDK}/targets/x86_64-linux/include")
set(PPU_LIBRARY_DIR "${PPU_SDK}/lib")

find_program(PPU_HGCC NAMES hgcc PATHS "${PPU_SDK}/bin" NO_DEFAULT_PATH REQUIRED)
if (NOT EXISTS "${PPU_INCLUDE_DIR}/hggc_runtime.h" OR NOT EXISTS "${PPU_INCLUDE_DIR}/acblas_v2.h")
    message(FATAL_ERROR "hggcrt3 headers not found under ${PPU_SDK}")
endif()

find_library(PPU_HGGCRT_LIBRARY NAMES hggcrt1 PATHS "${PPU_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(PPU_HGGC_LIBRARY NAMES hggc PATHS "${PPU_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(PPU_ACBLAS_LIBRARY NAMES acblas PATHS "${PPU_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)

set(GGML_PPU_ARCH "ppu_10" CACHE STRING "PPU architecture")
set_property(CACHE GGML_PPU_ARCH PROPERTY STRINGS ppu_10 ppu_15)
if (NOT GGML_PPU_ARCH STREQUAL "ppu_10" AND NOT GGML_PPU_ARCH STREQUAL "ppu_15")
    message(FATAL_ERROR "GGML_PPU_ARCH must be ppu_10 or ppu_15")
endif()

message(STATUS "PPU SDK found at ${PPU_SDK}")
message(STATUS "PPU compiler: ${PPU_HGCC}")
message(STATUS "PPU architecture: ${GGML_PPU_ARCH}")

file(GLOB GGML_HEADERS_PPU "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_PPU "../../include/ggml-cuda.h")

file(GLOB GGML_SOURCES_PPU "../ggml-cuda/*.cu")
file(GLOB SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_PPU ${SRCS})
file(GLOB SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_PPU ${SRCS})

ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda SRCS)
list(APPEND GGML_SOURCES_PPU ${SRCS})

set(PPU_DEFINE_FLAGS
    -DGGML_USE_PPU
    -DGGML_CUDA_NO_VMM
    -DGGML_CUDA_NO_FA
    -D_GNU_SOURCE
    -D_XOPEN_SOURCE=600
)
if (GGML_BACKEND_DL)
    list(APPEND PPU_DEFINE_FLAGS -DGGML_BACKEND_DL)
endif()
if (GGML_CUDA_FORCE_MMQ)
    list(APPEND PPU_DEFINE_FLAGS -DGGML_CUDA_FORCE_MMQ)
endif()
if (GGML_CUDA_FORCE_CUBLAS)
    list(APPEND PPU_DEFINE_FLAGS -DGGML_CUDA_FORCE_CUBLAS)
endif()
if (GGML_CUDA_NO_PEER_COPY)
    list(APPEND PPU_DEFINE_FLAGS -DGGML_CUDA_NO_PEER_COPY)
endif()
get_directory_property(PPU_DIRECTORY_DEFINES COMPILE_DEFINITIONS)
foreach(PPU_DEFINE IN LISTS PPU_DIRECTORY_DEFINES)
    if (PPU_DEFINE MATCHES "^GGML_CUDA_FA_")
        list(APPEND PPU_DEFINE_FLAGS "-D${PPU_DEFINE}")
    endif()
endforeach()

set(PPU_INCLUDE_FLAGS
    "-I${PPU_INCLUDE_DIR}"
    "-I${PPU_TARGET_INCLUDE_DIR}"
    "-I${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda"
    "-I${CMAKE_CURRENT_SOURCE_DIR}/.."
    "-I${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)

set(PPU_OBJECT_DIR "${CMAKE_CURRENT_BINARY_DIR}/ppu-objects")
file(MAKE_DIRECTORY "${PPU_OBJECT_DIR}")
set(GGML_OBJECTS_PPU)
foreach(PPU_SOURCE IN LISTS GGML_SOURCES_PPU)
    get_filename_component(PPU_SOURCE_ABS "${PPU_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    get_filename_component(PPU_SOURCE_NAME "${PPU_SOURCE_ABS}" NAME_WE)
    string(SHA256 PPU_SOURCE_HASH "${PPU_SOURCE_ABS}")
    string(SUBSTRING "${PPU_SOURCE_HASH}" 0 8 PPU_SOURCE_HASH)
    set(PPU_OBJECT "${PPU_OBJECT_DIR}/${PPU_SOURCE_NAME}-${PPU_SOURCE_HASH}.o")
    set(PPU_DEPFILE "${PPU_OBJECT}.d")
    set(PPU_SOURCE_DEFINE_FLAGS ${PPU_DEFINE_FLAGS})
    get_source_file_property(PPU_SOURCE_DEFINES "${PPU_SOURCE_ABS}" COMPILE_DEFINITIONS)
    foreach(PPU_DEFINE IN LISTS PPU_SOURCE_DEFINES)
        if (PPU_DEFINE MATCHES "^GGML_CUDA_FA_")
            list(APPEND PPU_SOURCE_DEFINE_FLAGS "-D${PPU_DEFINE}")
        endif()
    endforeach()
    add_custom_command(
        OUTPUT "${PPU_OBJECT}"
        MAIN_DEPENDENCY "${PPU_SOURCE_ABS}"
        DEPFILE "${PPU_DEPFILE}"
        COMMAND "${PPU_HGCC}"
                --forward-unknown-to-host-compiler
                --forward-unknown-to-host-linker
                "-arch=${GGML_PPU_ARCH}"
                -x hg
                -std=c++17
                -fPIC
                --expt-relaxed-constexpr
                ${PPU_SOURCE_DEFINE_FLAGS}
                ${PPU_INCLUDE_FLAGS}
                -MD
                -MF "${PPU_DEPFILE}"
                -MT "${PPU_OBJECT}"
                -c "${PPU_SOURCE_ABS}"
                -o "${PPU_OBJECT}"
        COMMENT "[hgcc] ${PPU_SOURCE_NAME}.cu"
        VERBATIM
    )
    set_source_files_properties("${PPU_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    list(APPEND GGML_OBJECTS_PPU "${PPU_OBJECT}")
endforeach()

ggml_add_backend_library(ggml-ppu ${GGML_HEADERS_PPU} ${GGML_OBJECTS_PPU})
set_target_properties(ggml-ppu PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${PPU_LIBRARY_DIR}")
target_include_directories(ggml-ppu PRIVATE ../ggml-cuda "${PPU_INCLUDE_DIR}" "${PPU_TARGET_INCLUDE_DIR}")
target_link_libraries(ggml-ppu PRIVATE
    "${PPU_HGGCRT_LIBRARY}"
    "${PPU_HGGC_LIBRARY}"
    "${PPU_ACBLAS_LIBRARY}"
)

if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

if (GGML_PPU_PCCL)
    find_library(PPU_PCCL_LIBRARY NAMES pccl PATHS "${PPU_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(ggml-ppu PRIVATE "${PPU_PCCL_LIBRARY}")
endif()

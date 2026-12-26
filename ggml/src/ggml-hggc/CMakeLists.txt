cmake_minimum_required(VERSION 3.20)

if (POLICY CMP0116)
    cmake_policy(SET CMP0116 NEW)
endif()

if (NOT DEFINED HGGC_SDK)
    if (DEFINED ENV{HGGC_SDK})
        set(HGGC_SDK "$ENV{HGGC_SDK}")
    else()
        message(FATAL_ERROR "HGGC_SDK must point to an hggcrt3 SDK")
    endif()
endif()

get_filename_component(HGGC_SDK "${HGGC_SDK}" ABSOLUTE)
set(HGGC_INCLUDE_DIR "${HGGC_SDK}/include")
set(HGGC_TARGET_INCLUDE_DIR "${HGGC_SDK}/targets/x86_64-linux/include")
set(HGGC_LIBRARY_DIR "${HGGC_SDK}/lib")

find_program(HGGC_HGCC NAMES hgcc PATHS "${HGGC_SDK}/bin" NO_DEFAULT_PATH REQUIRED)
if (NOT EXISTS "${HGGC_INCLUDE_DIR}/hggc_runtime.h" OR NOT EXISTS "${HGGC_INCLUDE_DIR}/acblas_v2.h")
    message(FATAL_ERROR "hggcrt3 headers not found under ${HGGC_SDK}")
endif()

find_library(HGGC_HGGCRT_LIBRARY NAMES hggcrt1 PATHS "${HGGC_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(HGGC_HGGC_LIBRARY NAMES hggc PATHS "${HGGC_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(HGGC_ACBLAS_LIBRARY NAMES acblas PATHS "${HGGC_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)

set(GGML_HGGC_ARCH "ppu_10" CACHE STRING "HGGC architecture")
set_property(CACHE GGML_HGGC_ARCH PROPERTY STRINGS ppu_10 ppu_15)
if (NOT GGML_HGGC_ARCH STREQUAL "ppu_10" AND NOT GGML_HGGC_ARCH STREQUAL "ppu_15")
    message(FATAL_ERROR "GGML_HGGC_ARCH must be ppu_10 or ppu_15")
endif()

message(STATUS "HGGC SDK found at ${HGGC_SDK}")
message(STATUS "HGGC compiler: ${HGGC_HGCC}")
message(STATUS "HGGC architecture: ${GGML_HGGC_ARCH}")

file(GLOB GGML_HEADERS_HGGC "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_HGGC "../../include/ggml-cuda.h")

file(GLOB GGML_SOURCES_HGGC "../ggml-cuda/*.cu")
file(GLOB SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_HGGC ${SRCS})
file(GLOB SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_HGGC ${SRCS})

ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda SRCS)
list(APPEND GGML_SOURCES_HGGC ${SRCS})

set(HGGC_DEFINE_FLAGS
    -DGGML_USE_HGGC
    -DGGML_CUDA_NO_VMM
    -DGGML_CUDA_NO_FA
    -D_GNU_SOURCE
    -D_XOPEN_SOURCE=600
)
if (GGML_BACKEND_DL)
    list(APPEND HGGC_DEFINE_FLAGS -DGGML_BACKEND_DL)
endif()
if (GGML_CUDA_FORCE_MMQ)
    list(APPEND HGGC_DEFINE_FLAGS -DGGML_CUDA_FORCE_MMQ)
endif()
if (GGML_CUDA_FORCE_CUBLAS)
    list(APPEND HGGC_DEFINE_FLAGS -DGGML_CUDA_FORCE_CUBLAS)
endif()
if (GGML_CUDA_NO_PEER_COPY)
    list(APPEND HGGC_DEFINE_FLAGS -DGGML_CUDA_NO_PEER_COPY)
endif()
get_directory_property(HGGC_DIRECTORY_DEFINES COMPILE_DEFINITIONS)
foreach(HGGC_DEFINE IN LISTS HGGC_DIRECTORY_DEFINES)
    if (HGGC_DEFINE MATCHES "^GGML_CUDA_FA_")
        list(APPEND HGGC_DEFINE_FLAGS "-D${HGGC_DEFINE}")
    endif()
endforeach()

set(HGGC_INCLUDE_FLAGS
    "-I${HGGC_INCLUDE_DIR}"
    "-I${HGGC_TARGET_INCLUDE_DIR}"
    "-I${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda"
    "-I${CMAKE_CURRENT_SOURCE_DIR}/.."
    "-I${CMAKE_CURRENT_SOURCE_DIR}/../../include"
)

set(HGGC_OBJECT_DIR "${CMAKE_CURRENT_BINARY_DIR}/hggc-objects")
file(MAKE_DIRECTORY "${HGGC_OBJECT_DIR}")
set(GGML_OBJECTS_HGGC)
foreach(HGGC_SOURCE IN LISTS GGML_SOURCES_HGGC)
    get_filename_component(HGGC_SOURCE_ABS "${HGGC_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    get_filename_component(HGGC_SOURCE_NAME "${HGGC_SOURCE_ABS}" NAME_WE)
    string(SHA256 HGGC_SOURCE_HASH "${HGGC_SOURCE_ABS}")
    string(SUBSTRING "${HGGC_SOURCE_HASH}" 0 8 HGGC_SOURCE_HASH)
    set(HGGC_OBJECT "${HGGC_OBJECT_DIR}/${HGGC_SOURCE_NAME}-${HGGC_SOURCE_HASH}.o")
    set(HGGC_DEPFILE "${HGGC_OBJECT}.d")
    set(HGGC_SOURCE_DEFINE_FLAGS ${HGGC_DEFINE_FLAGS})
    get_source_file_property(HGGC_SOURCE_DEFINES "${HGGC_SOURCE_ABS}" COMPILE_DEFINITIONS)
    foreach(HGGC_DEFINE IN LISTS HGGC_SOURCE_DEFINES)
        if (HGGC_DEFINE MATCHES "^GGML_CUDA_FA_")
            list(APPEND HGGC_SOURCE_DEFINE_FLAGS "-D${HGGC_DEFINE}")
        endif()
    endforeach()
    add_custom_command(
        OUTPUT "${HGGC_OBJECT}"
        MAIN_DEPENDENCY "${HGGC_SOURCE_ABS}"
        DEPFILE "${HGGC_DEPFILE}"
        COMMAND "${HGGC_HGCC}"
                --forward-unknown-to-host-compiler
                --forward-unknown-to-host-linker
                "-arch=${GGML_HGGC_ARCH}"
                -x hg
                -std=c++17
                -fPIC
                --expt-relaxed-constexpr
                ${HGGC_SOURCE_DEFINE_FLAGS}
                ${HGGC_INCLUDE_FLAGS}
                -MD
                -MF "${HGGC_DEPFILE}"
                -MT "${HGGC_OBJECT}"
                -c "${HGGC_SOURCE_ABS}"
                -o "${HGGC_OBJECT}"
        COMMENT "[hgcc] ${HGGC_SOURCE_NAME}.cu"
        VERBATIM
    )
    set_source_files_properties("${HGGC_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    list(APPEND GGML_OBJECTS_HGGC "${HGGC_OBJECT}")
endforeach()

ggml_add_backend_library(ggml-hggc ${GGML_HEADERS_HGGC} ${GGML_OBJECTS_HGGC})
set_target_properties(ggml-hggc PROPERTIES LINKER_LANGUAGE CXX BUILD_RPATH "${HGGC_LIBRARY_DIR}")
target_include_directories(ggml-hggc PRIVATE ../ggml-cuda "${HGGC_INCLUDE_DIR}" "${HGGC_TARGET_INCLUDE_DIR}")
target_link_libraries(ggml-hggc PRIVATE
    "${HGGC_HGGCRT_LIBRARY}"
    "${HGGC_HGGC_LIBRARY}"
    "${HGGC_ACBLAS_LIBRARY}"
)

if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

if (GGML_HGGC_PCCL)
    find_library(HGGC_PCCL_LIBRARY NAMES pccl PATHS "${HGGC_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    target_link_libraries(ggml-hggc PRIVATE "${HGGC_PCCL_LIBRARY}")
endif()

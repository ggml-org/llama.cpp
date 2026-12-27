if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64)$")
    message(FATAL_ERROR "OpenVINO: OpenVINO toolkit supports x86-64 and arm64 but not ${CMAKE_SYSTEM_PROCESSOR}")
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime Threading)
find_package(OpenCL REQUIRED)

message(STATUS "Found OpenVINO: ${OpenVINO_DIR} (found version \"${OpenVINO_VERSION}\")")

file(GLOB_RECURSE GGML_HEADERS_OPENVINO CONFIGURE_DEPENDS "*.h" "*.hpp")
file(GLOB_RECURSE GGML_SOURCES_OPENVINO CONFIGURE_DEPENDS "*.cpp")

# the key of the compiled model cache holds this hash, so a model that older code converted is not used again
# not named .h: in an in-source build, the globs above would find it
set(GGML_OPENVINO_SOURCE_HASH_INC "${CMAKE_CURRENT_BINARY_DIR}/ggml-openvino-source-hash.inc")
# changes when a file is added or removed, also when no other file changes
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ggml-openvino-source-list.txt" CONTENT "${GGML_SOURCES_OPENVINO};${GGML_HEADERS_OPENVINO}")
add_custom_command(
    OUTPUT "${GGML_OPENVINO_SOURCE_HASH_INC}"
    COMMAND "${CMAKE_COMMAND}" "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUTPUT=${GGML_OPENVINO_SOURCE_HASH_INC}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/source-hash.cmake"
    DEPENDS ${GGML_SOURCES_OPENVINO} ${GGML_HEADERS_OPENVINO} source-hash.cmake
            "${CMAKE_CURRENT_BINARY_DIR}/ggml-openvino-source-list.txt"
    VERBATIM
)

ggml_add_backend_library(ggml-openvino
    ${GGML_SOURCES_OPENVINO}
    ${GGML_HEADERS_OPENVINO}
    "${GGML_OPENVINO_SOURCE_HASH_INC}"
)

target_include_directories(ggml-openvino PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

target_link_libraries(ggml-openvino PRIVATE openvino::runtime openvino::threading OpenCL::OpenCL)

# the OpenVINO RTTI macros take one argument and leave __VA_ARGS__ empty, which -Wpedantic reports
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    target_compile_options(ggml-openvino PRIVATE -Wno-gnu-zero-variadic-macro-arguments)
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(ggml-openvino PRIVATE -Wno-pedantic)
endif()

if (WIN32)
    target_link_libraries(ggml-openvino PRIVATE psapi)
endif()

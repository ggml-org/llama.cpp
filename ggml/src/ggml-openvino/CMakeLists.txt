if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64)$")
    message(FATAL_ERROR "OpenVINO: OpenVINO toolkit supports x86-64 and arm64 but not ${CMAKE_SYSTEM_PROCESSOR}")
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime Threading)
find_package(OpenCL REQUIRED)

message(STATUS "Found OpenVINO: ${OpenVINO_DIR} (found version \"${OpenVINO_VERSION}\")")

file(GLOB_RECURSE GGML_HEADERS_OPENVINO "*.h" "*.hpp")
file(GLOB_RECURSE GGML_SOURCES_OPENVINO "*.cpp")

ggml_add_backend_library(ggml-openvino
    ${GGML_SOURCES_OPENVINO}
    ${GGML_HEADERS_OPENVINO}
)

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

# Core features that not every ggml tree has
include(CheckCXXSourceCompiles)
unset(GGML_OPENVINO_HAS_BUFFER_TENSOR_N CACHE)
unset(GGML_OPENVINO_HAS_FA_BIAS CACHE)
set(CMAKE_REQUIRED_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/../../include" "${CMAKE_CURRENT_SOURCE_DIR}/..")
check_cxx_source_compiles("#include <ggml-backend-impl.h>
int main() { ggml_backend_buffer_i i{}; return i.set_tensor_n != nullptr; }"
    GGML_OPENVINO_HAS_BUFFER_TENSOR_N)
# compile only: the inline helpers of ggml-impl.h need symbols from ggml-base
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
check_cxx_source_compiles("#include <ggml-impl.h>
using fn = decltype(&ggml_flash_attn_ext_has_bias);
int main() { return 0; }"
    GGML_OPENVINO_HAS_FA_BIAS)
unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
unset(CMAKE_REQUIRED_INCLUDES)
if(GGML_OPENVINO_HAS_BUFFER_TENSOR_N)
    target_compile_definitions(ggml-openvino PRIVATE GGML_OPENVINO_HAS_BUFFER_TENSOR_N=1)
endif()
if(GGML_OPENVINO_HAS_FA_BIAS)
    target_compile_definitions(ggml-openvino PRIVATE GGML_OPENVINO_HAS_FA_BIAS=1)
endif()

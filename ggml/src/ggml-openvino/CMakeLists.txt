if (NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64)$")
    message(FATAL_ERROR "OpenVINO: OpenVINO toolkit supports x86-64 and arm64 but not ${CMAKE_SYSTEM_PROCESSOR}")
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime Threading)
find_package(OpenCL REQUIRED)

message(STATUS "Found OpenVINO: ${OpenVINO_DIR} (found version \"${OpenVINO_VERSION}\")")

file(GLOB_RECURSE GGML_HEADERS_OPENVINO CONFIGURE_DEPENDS "*.h" "*.hpp")
file(GLOB_RECURSE GGML_SOURCES_OPENVINO CONFIGURE_DEPENDS "*.cpp")

# part of the key of the compiled model cache, so a model that older code converted is not used again
set(hashes "")
foreach (file IN LISTS GGML_SOURCES_OPENVINO GGML_HEADERS_OPENVINO)
    file(SHA256 ${file} hash)
    string(APPEND hashes ${hash})
endforeach()
string(SHA256 hash ${hashes})
string(SUBSTRING ${hash} 0 16 hash)
# .inc: in an in-source build, the glob above does not find it
file(GENERATE OUTPUT ggml-openvino-source-hash.inc CONTENT "#define GGML_OPENVINO_SOURCE_HASH 0x${hash}ull\n")
# run CMake again when a source file changes, to update the hash
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GGML_SOURCES_OPENVINO} ${GGML_HEADERS_OPENVINO})

ggml_add_backend_library(ggml-openvino
    ${GGML_SOURCES_OPENVINO}
    ${GGML_HEADERS_OPENVINO}
)

target_include_directories(ggml-openvino PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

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

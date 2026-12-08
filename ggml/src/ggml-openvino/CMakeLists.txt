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

# The early weight release of GGML_OPENVINO_RELEASE_WEIGHTS derives from the declaration of ov::AlignedBuffer in
# openvino/aligned_buffer.hpp. Build it only if a class derived from that declaration links against the OpenVINO found
# here: a library with another layout (an OpenVINO 2026.5 pre-release, for example) lacks some of the symbols it names.
# Without it, the weights are released after compilation.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/..")
    set(CMAKE_REQUIRED_LIBRARIES openvino::runtime)
    unset(GGML_OPENVINO_HAS_EVICT_HINT CACHE)  # test again when OpenVINO changes
    check_cxx_source_compiles("#include \"ggml-openvino/openvino/aligned_buffer.hpp\"
struct view : ov::AlignedBuffer {
    std::shared_ptr<ov::IBufferDescriptor> get_descriptor() const override { return ov::create_base_descriptor(0, 0, nullptr); }
};
int main() { return std::make_shared<view>()->get_descriptor() != nullptr; }"
        GGML_OPENVINO_HAS_EVICT_HINT)
    cmake_pop_check_state()
    if (GGML_OPENVINO_HAS_EVICT_HINT)
        target_compile_definitions(ggml-openvino PRIVATE GGML_OPENVINO_HAS_EVICT_HINT=1)
    endif()
endif()

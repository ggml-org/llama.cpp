find_library(FOUNDATION_LIBRARY Foundation REQUIRED)
find_library(METAL_FRAMEWORK    Metal      REQUIRED)

set(Q4M_SHADER_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/common.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemv-gemm.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/hc.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/moe.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gdn.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/attn.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/mtp.metal
)

set(Q4M_SHADER_INC "${CMAKE_CURRENT_BINARY_DIR}/qwen4_metal_shaders.inc")

add_custom_command(
    OUTPUT "${Q4M_SHADER_INC}"
    COMMAND ${CMAKE_COMMAND}
        -DOUT_FILE=${Q4M_SHADER_INC}
        -DCONFIG_H=${CMAKE_CURRENT_SOURCE_DIR}/qwen4-metal-config.h
        -DSHADER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/shaders
        -P ${CMAKE_CURRENT_SOURCE_DIR}/embed-shaders.cmake
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/embed-shaders.cmake
        ${CMAKE_CURRENT_SOURCE_DIR}/qwen4-metal-config.h
        ${Q4M_SHADER_FILES}
    COMMENT "Embedding Qwen4-35B-A3B distilled Metal shaders"
)

add_library(llama-distilled-qwen4-metal SHARED
    plugin.mm
    loader.mm
    expert-cache.mm
    engine.mm
    ${Q4M_SHADER_INC}
)

set_source_files_properties(plugin.mm loader.mm expert-cache.mm engine.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc -ObjC++"
)

target_include_directories(llama-distilled-qwen4-metal PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/ggml/include
)

target_compile_features(llama-distilled-qwen4-metal PRIVATE cxx_std_17)

target_link_libraries(llama-distilled-qwen4-metal PRIVATE
    ggml-base
    ${FOUNDATION_LIBRARY}
    ${METAL_FRAMEWORK}
)

set_target_properties(llama-distilled-qwen4-metal PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
)

include(GNUInstallDirs)
install(TARGETS llama-distilled-qwen4-metal LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

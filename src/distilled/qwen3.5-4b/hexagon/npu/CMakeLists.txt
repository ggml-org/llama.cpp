cmake_minimum_required(VERSION 3.22.2)
project(distilled-qwen35-htp C CXX ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

if (NOT LLAMA_ROOT_DIR)
    get_filename_component(LLAMA_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
endif()

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${LLAMA_ROOT_DIR}/ggml/include
    ${LLAMA_ROOT_DIR}/ggml/src
    ${CMAKE_CURRENT_SOURCE_DIR}/../common
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}
)

set(HTP_LIB distilled-qwen35-htp-${DSP_VERSION})

add_library(${HTP_LIB} SHARED
    entry.c
    htp-base.c
    qwen35-step.c
    qwen35-ffn.c
    qwen35-gdn.c
    qwen35-attn.c
    qwen35-decode.c
    qwen35-hmx.c
    ${CMAKE_CURRENT_BINARY_DIR}/qwen35_htp_skel.c
)

target_compile_definitions(${HTP_LIB} PRIVATE
    $<IF:$<BOOL:${HEXAGON_HTP_DEBUG}>,HTP_DEBUG=1,NDEBUG=1>
    $<IF:$<BOOL:${HEXAGON_HTP_DEBUG}>,FARF_HIGH=1,>
    $<IF:$<BOOL:${DISTILLED_TRACE}>,DISTILLED_TRACE=1,DISTILLED_TRACE=0>
)

build_idl(../common/qwen35_htp.idl ${HTP_LIB})

set_target_properties(${HTP_LIB} PROPERTIES EXPORT_COMPILE_COMMANDS ON)

if (NOT Python3_EXECUTABLE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()

add_custom_command(TARGET ${HTP_LIB} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E echo "Adding SWIV section $<TARGET_FILE_NAME:${HTP_LIB}>"
    COMMAND ${Python3_EXECUTABLE} ${LLAMA_ROOT_DIR}/ggml/src/ggml-hexagon/htp/htp-swiv.py -i $<TARGET_FILE:${HTP_LIB}> -o $<TARGET_FILE:${HTP_LIB}>
    VERBATIM
)

install(TARGETS ${HTP_LIB})

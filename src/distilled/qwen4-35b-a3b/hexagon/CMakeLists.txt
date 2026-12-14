file(TO_CMAKE_PATH "${HEXAGON_SDK_ROOT}"   HEXAGON_SDK_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)

if (NOT IS_DIRECTORY "${HEXAGON_SDK_ROOT}")
    message(FATAL_ERROR "HEXAGON_SDK_ROOT does not point to a valid Hexagon SDK directory: ${HEXAGON_SDK_ROOT}")
endif()

if (NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
    file(READ "${HEXAGON_SDK_ROOT}/hexagon_sdk.json" _Q4_HEX_SDK_JSON)
    string(JSON _Q4_HEX_TOOLS_REL GET ${_Q4_HEX_SDK_JSON} "root" "tools" "info" 0 "path")
    set(HEXAGON_TOOLS_ROOT "${HEXAGON_SDK_ROOT}/${_Q4_HEX_TOOLS_REL}")
    file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)
    if (NOT IS_DIRECTORY "${HEXAGON_TOOLS_ROOT}")
        message(FATAL_ERROR "HEXAGON_TOOLS_ROOT does not point to valid Hexagon tools: ${HEXAGON_TOOLS_ROOT}")
    endif()
endif()

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include(ExternalProject)
include(GNUInstallDirs)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_library(qwen4_htp_iface OBJECT
    ${CMAKE_CURRENT_BINARY_DIR}/qwen4_htp_stub.c
)
set_target_properties(qwen4_htp_iface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(qwen4_htp_iface PUBLIC
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${HEXAGON_SDK_ROOT}/ipc/fastrpc/incs
    ${HEXAGON_SDK_ROOT}/utils/examples
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_BINARY_DIR}
)
build_idl(common/qwen4_htp.idl qwen4_htp_iface)

if (CMAKE_SYSTEM_NAME MATCHES Windows)
    target_precompile_headers(qwen4_htp_iface PUBLIC <sal.h>)
endif()

set(DISTILLED_Q4_HOST_TARGET llama-distilled-qwen4-hexagon)

add_library(${DISTILLED_Q4_HOST_TARGET} SHARED
    host/plugin.cpp
    host/driver.cpp
    host/loader.cpp
    host/expert-cache.cpp
    host/engine.cpp
    host/repack-gguf.cpp
)

set_target_properties(${DISTILLED_Q4_HOST_TARGET} PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
)

target_include_directories(${DISTILLED_Q4_HOST_TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/host
    ${CMAKE_CURRENT_BINARY_DIR}
    ${PROJECT_SOURCE_DIR}/ggml/include
    ${PROJECT_SOURCE_DIR}/ggml/src
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${HEXAGON_SDK_ROOT}/ipc/fastrpc/incs
)

target_compile_definitions(${DISTILLED_Q4_HOST_TARGET} PRIVATE
    $<IF:$<BOOL:${LLAMA_DISTILLED_HEXAGON_TRACE}>,DISTILLED_TRACE=1,DISTILLED_TRACE=0>
)

if (WIN32)
    # some clang-cl drivers do not predefine ARM64 macros for winnt.h
    target_compile_definitions(${DISTILLED_Q4_HOST_TARGET} PRIVATE _M_ARM64=1 _ARM64_=1 NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(${DISTILLED_Q4_HOST_TARGET} PRIVATE advapi32)
endif()

target_link_libraries(${DISTILLED_Q4_HOST_TARGET} PRIVATE
    qwen4_htp_iface
    ${CMAKE_DL_LIBS}
)

if (CMAKE_SYSTEM_NAME MATCHES Android)
    target_link_libraries(${DISTILLED_Q4_HOST_TARGET} PRIVATE log)
elseif (NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(${DISTILLED_Q4_HOST_TARGET} PRIVATE Threads::Threads)
endif()

set(DISTILLED_Q4_SKELS)
set(DISTILLED_Q4_SKEL_TARGETS)
foreach(V IN LISTS LLAMA_DISTILLED_HEXAGON_ARCHS)
    ExternalProject_Add(distilled-qwen4-htp-${V}
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/npu
        BUILD_ALWAYS ON
        CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=${LLAMA_DISTILLED_HTP_BUILD_TYPE}
            -DCMAKE_TOOLCHAIN_FILE=${PROJECT_SOURCE_DIR}/ggml/src/ggml-hexagon/htp/cmake-toolchain.cmake
            -DCMAKE_INSTALL_LIBDIR=${CMAKE_CURRENT_BINARY_DIR}
            -DLLAMA_ROOT_DIR=${PROJECT_SOURCE_DIR}
            -DHEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT}
            -DHEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT}
            -DHEXAGON_HTP_DEBUG=${LLAMA_DISTILLED_HTP_DEBUG}
            -DDISTILLED_TRACE=${LLAMA_DISTILLED_HEXAGON_TRACE}
            -DDSP_VERSION=${V}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -DPREBUILT_LIB_DIR=toolv21_${V}
    )
    list(APPEND DISTILLED_Q4_SKELS ${CMAKE_CURRENT_BINARY_DIR}/libdistilled-qwen4-htp-${V}.so)
    list(APPEND DISTILLED_Q4_SKEL_TARGETS distilled-qwen4-htp-${V})
endforeach()

install(TARGETS ${DISTILLED_Q4_HOST_TARGET}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
if (WIN32)
    install(FILES ${DISTILLED_Q4_SKELS} DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
    install(FILES ${DISTILLED_Q4_SKELS} DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

set(_Q4_HTP_CERT "${GGML_HEXAGON_HTP_CERT}")
if (NOT _Q4_HTP_CERT AND DEFINED ENV{HEXAGON_HTP_CERT})
    set(_Q4_HTP_CERT "$ENV{HEXAGON_HTP_CERT}")
endif()

if (CMAKE_SYSTEM_NAME MATCHES Windows AND _Q4_HTP_CERT)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/arm64"      WINSDK_BIN0_ARM64)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/x86"        WINSDK_BIN0_X86)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/arm64" WINSDK_BIN1_ARM64)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/x86"   WINSDK_BIN1_X86)
    set(WINSDK_PATHS ${WINSDK_BIN0_ARM64} ${WINSDK_BIN0_X86} ${WINSDK_BIN1_ARM64} ${WINSDK_BIN1_X86})

    find_program(INF2CAT  NAMES inf2cat.exe  PATHS ${WINSDK_PATHS} REQUIRED)
    find_program(SIGNTOOL NAMES signtool.exe PATHS ${WINSDK_PATHS} REQUIRED)

    message(STATUS "llama-distilled: using ${_Q4_HTP_CERT} to sign libdistilled-qwen4-htp skels")

    set(_Q4_INF_SRC_FILES "")
    set(_Q4_INF_DRV_FILES "")
    foreach(V IN LISTS LLAMA_DISTILLED_HEXAGON_ARCHS)
        string(APPEND _Q4_INF_SRC_FILES "libdistilled-qwen4-htp-${V}.so = 1\n")
        string(APPEND _Q4_INF_DRV_FILES "libdistilled-qwen4-htp-${V}.so,,,0x10 ;COPYFLG_NO_OVERWRITE\n")
    endforeach()

    set(_Q4_HTP_INF ${CMAKE_CURRENT_BINARY_DIR}/libdistilled-qwen4-htp.inf)
    set(_Q4_HTP_CAT ${CMAKE_CURRENT_BINARY_DIR}/libdistilled-qwen4-htp.cat)
    file(WRITE ${_Q4_HTP_INF}
"[Version]
Signature   = \"$WINDOWS NT$\"
Class       = ComputeAccelerator
ClassGuid   = {F01A9D53-3FF6-48D2-9F97-C8A7004BE10C}
Provider    = %GGML%
DriverVer   = 01/01/2026,1.0.0.0
CatalogFile = libdistilled-qwen4-htp.cat
PnpLockDown = 1

[DestinationDirs]
Drivers_Dir = 13

[SourceDisksNames]
1 = %DiskId%

[SourceDisksFiles]
${_Q4_INF_SRC_FILES}
[ControlFlags]
ExcludeFromSelect = *

[DefaultInstall.NTarm64]
CopyFiles=Drivers_Dir

[Drivers_Dir]
${_Q4_INF_DRV_FILES}
[Strings]
GGML   = 'GGML'
DiskId = 'GGML Distilled Qwen4 HTP library'
")

    add_custom_target(distilled-qwen4-htp-cat
        BYPRODUCTS ${_Q4_HTP_CAT}
        DEPENDS ${DISTILLED_Q4_SKEL_TARGETS}
        COMMAND ${INF2CAT} /driver:${CMAKE_CURRENT_BINARY_DIR} /os:10_25H2_ARM64
        COMMAND ${SIGNTOOL} sign /fd sha256 /f ${_Q4_HTP_CERT} ${_Q4_HTP_CAT}
        COMMENT "generating and signing libdistilled-qwen4-htp.cat file"
        VERBATIM
    )

    add_dependencies(${DISTILLED_Q4_HOST_TARGET} distilled-qwen4-htp-cat)
    install(FILES ${_Q4_HTP_CAT} DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

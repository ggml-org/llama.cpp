set(TARGET_NAME ggml-hexagon)

set(HEXAGON_HOST_SOURCES
    ggml-hexagon.cpp
    htp-common.h
    htp-kparams.cpp
    htp-kparams.h
    htp-opnode.cpp
    htp-opnode.h
    htp-fusion.cpp
    htp-fusion.h
    htp-lower.cpp
    htp-lower.h
    htp-repack.cpp
    htp-repack.h
    htp-drv.h
    ../../include/ggml-hexagon.h)

if (GGML_HEXAGON_STUB)
    message(STATUS "hexagon: building with stubbed HTP/FastRPC (no Hexagon SDK)")

    ggml_add_backend_library(${TARGET_NAME}
        ${HEXAGON_HOST_SOURCES}
        stub/htp-drv-stub.cpp)

    target_include_directories(${TARGET_NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/stub
        ${CMAKE_CURRENT_SOURCE_DIR}/htp)
    return()
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
if (NOT HEXAGON_SDK_ROOT)
    set(HEXAGON_SDK_ROOT "$ENV{HEXAGON_SDK_ROOT}")
endif()
if (NOT HEXAGON_TOOLS_ROOT)
    set(HEXAGON_TOOLS_ROOT "$ENV{HEXAGON_TOOLS_ROOT}")
endif()
set(HEXAGON_TOOLCHAIN_ARGS validate "--sdk-root=${HEXAGON_SDK_ROOT}" "--tools-root=${HEXAGON_TOOLS_ROOT}")
if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    list(APPEND HEXAGON_TOOLCHAIN_ARGS --target android "--ndk-root=${CMAKE_ANDROID_NDK}")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Windows")
    list(APPEND HEXAGON_TOOLCHAIN_ARGS --target windows)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND HEXAGON_TOOLCHAIN_ARGS --target linux)
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/toolchain.json" "${CMAKE_CURRENT_SOURCE_DIR}/toolchain.py")
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/toolchain.py" ${HEXAGON_TOOLCHAIN_ARGS}
    RESULT_VARIABLE HEXAGON_TOOLCHAIN_STATUS OUTPUT_VARIABLE HEXAGON_TOOLCHAIN_PATHS
    ERROR_VARIABLE HEXAGON_TOOLCHAIN_ERROR OUTPUT_STRIP_TRAILING_WHITESPACE)
if (NOT HEXAGON_TOOLCHAIN_STATUS EQUAL 0)
    message(FATAL_ERROR "Hexagon toolchain validation failed: ${HEXAGON_TOOLCHAIN_ERROR}")
endif()
string(JSON HEXAGON_SDK_ROOT GET "${HEXAGON_TOOLCHAIN_PATHS}" HEXAGON_SDK_ROOT)
string(JSON HEXAGON_TOOLS_ROOT GET "${HEXAGON_TOOLCHAIN_PATHS}" HEXAGON_TOOLS_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_SDK_ROOT}" HEXAGON_SDK_ROOT)
file(TO_CMAKE_PATH "${HEXAGON_TOOLS_ROOT}" HEXAGON_TOOLS_ROOT)
message(STATUS "hexagon: toolchain manifest ${CMAKE_CURRENT_SOURCE_DIR}/toolchain.json")

message(STATUS "hexagon: using ${HEXAGON_SDK_ROOT} and ${HEXAGON_TOOLS_ROOT} for building libggml-htp skels")

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)
include(ExternalProject)

option(GGML_HEXAGON_HTP_DEBUG  "ggml-hexagon: enable HTP debug output" OFF)
set(GGML_HEXAGON_HTP_BUILD_TYPE "Release" CACHE STRING "ggml-hexagon: HTP skel build type (Release, RelWithDebInfo, Debug)")
set(GGML_HEXAGON_HTP_CERT  "$ENV{HEXAGON_HTP_CERT}" CACHE PATH "ggml-hexagon: enable HTP library signing using certificate")

add_library(htp_iface OBJECT
    ${CMAKE_CURRENT_BINARY_DIR}/htp_iface_stub.c)

set_target_properties(htp_iface PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(htp_iface PUBLIC
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/utils/examples
    ${CMAKE_CURRENT_SOURCE_DIR}/htp
    ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(htp_iface PRIVATE
    ${HEXAGON_SDK_ROOT}/incs/stddef)

build_idl(htp/htp_iface.idl htp_iface)

if (CMAKE_SYSTEM_NAME MATCHES Android)
    target_link_options(htp_iface PUBLIC -llog -ldl)
elseif (CMAKE_SYSTEM_NAME MATCHES Windows)
    target_precompile_headers(htp_iface PUBLIC <sal.h>)
else()
    target_link_options(htp_iface PUBLIC -ldl)
endif()

ggml_add_backend_library(${TARGET_NAME}
    ${HEXAGON_HOST_SOURCES}
    htp-drv.cpp
    libdl.h)

if (WIN32)
    # some clang-cl drivers do not predefine ARM64 macros for winnt.h
    target_compile_definitions(${TARGET_NAME} PRIVATE _M_ARM64=1 _ARM64_=1)
endif()

target_link_libraries(${TARGET_NAME} PRIVATE htp_iface)
target_include_directories(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/htp ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(${TARGET_NAME} SYSTEM PRIVATE ${HEXAGON_SDK_ROOT}/incs/stddef)

# Build HTP skels
set(HTP_SKELS)
set(HTP_PROJECTS)
function(build_htp_skel V)
    ExternalProject_Add(htp-${V}
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/htp BUILD_ALWAYS ON
        CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=${GGML_HEXAGON_HTP_BUILD_TYPE}
            -DCMAKE_TOOLCHAIN_FILE=${CMAKE_CURRENT_SOURCE_DIR}/htp/cmake-toolchain.cmake
            -DCMAKE_INSTALL_LIBDIR=${CMAKE_CURRENT_BINARY_DIR}
            -DHEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT}
            -DHEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT}
            -DHEXAGON_HTP_DEBUG=${GGML_HEXAGON_HTP_DEBUG}
            -DDSP_VERSION=${V}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -DPREBUILT_LIB_DIR="toolv21_${V}")
    list(APPEND HTP_SKELS ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp-${V}.so)
    list(APPEND HTP_PROJECTS htp-${V})
    set(HTP_SKELS ${HTP_SKELS} PARENT_SCOPE)
    set(HTP_PROJECTS ${HTP_PROJECTS} PARENT_SCOPE)
endfunction()

build_htp_skel(v69)
build_htp_skel(v73)
build_htp_skel(v75)
build_htp_skel(v79)
build_htp_skel(v81)
build_htp_skel(v85)

# Install Hexagon skels required at runtime
install(FILES ${HTP_SKELS} TYPE LIB)

if (CMAKE_SYSTEM_NAME MATCHES Windows AND GGML_HEXAGON_HTP_CERT)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/arm64"      WINSDK_BIN0_ARM64)
    file(TO_CMAKE_PATH "$ENV{WINDOWS_SDK_BIN}/x86"        WINSDK_BIN0_X86)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/arm64" WINSDK_BIN1_ARM64)
    file(TO_CMAKE_PATH "$ENV{WindowsSdkVerBinPath}/x86"   WINSDK_BIN1_X86)

    set(WINSDK_PATHS ${WINSDK_BIN0_ARM64} ${WINSDK_BIN0_X86} ${WINSDK_BIN1_ARM64} ${WINSDK_BIN1_X86})

    find_program(INF2CAT  NAMES inf2cat.exe  PATHS ${WINSDK_PATHS} REQUIRED)
    find_program(SIGNTOOL NAMES signtool.exe PATHS ${WINSDK_PATHS} REQUIRED)

    message(STATUS "hexagon: using ${GGML_HEXAGON_HTP_CERT} to sign libggml-htp skels")

    set(LIBGGML_HTP_CAT ${CMAKE_CURRENT_BINARY_DIR}/libggml-htp.cat)
    add_custom_target(libggml-htp-cat
        BYPRODUCTS ${LIBGGML_HTP_CAT}
        DEPENDS libggml-htp.inf ${HTP_PROJECTS}
        COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/libggml-htp.inf ${CMAKE_CURRENT_BINARY_DIR}
        COMMAND ${INF2CAT} /driver:${CMAKE_CURRENT_BINARY_DIR} /os:10_25H2_ARM64
        COMMAND ${SIGNTOOL} sign /fd sha256 /f ${GGML_HEXAGON_HTP_CERT} ${LIBGGML_HTP_CAT}
        COMMENT "generating and signing libggml-htp.cat file"
        VERBATIM
    )

    add_dependencies(${TARGET_NAME} libggml-htp-cat)
    install(FILES ${LIBGGML_HTP_CAT} TYPE LIB)
endif()

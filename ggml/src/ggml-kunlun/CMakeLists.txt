if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Kunlun: only Linux is supported")
endif()

set(KUNLUN_SDK_ROOT "$ENV{KUNLUN_SDK_ROOT}" CACHE PATH "Kunlun SDK directory")
if (NOT KUNLUN_SDK_ROOT OR NOT EXISTS "${KUNLUN_SDK_ROOT}/xre/include/xpu/runtime.h" OR
    NOT EXISTS "${KUNLUN_SDK_ROOT}/xre/so/libcudart.so")
    message(FATAL_ERROR "Kunlun: set KUNLUN_SDK_ROOT to a Kunlun SDK with XRE, XBLAS and XDNN")
endif()

set(KUNLUN_XRE_DIR   "${KUNLUN_SDK_ROOT}/xre")
set(KUNLUN_XBLAS_DIR "${KUNLUN_SDK_ROOT}/xhpc/xblas")
set(KUNLUN_XDNN_DIR  "${KUNLUN_SDK_ROOT}/xhpc/xdnn")

ggml_add_backend_library(ggml-kunlun
    ggml-kunlun.cpp
    ggml-kunlun-ops.h
    kunlun-xblas.cpp
    kunlun-xdnn.cpp
    ../../include/ggml-kunlun.h)

target_include_directories(ggml-kunlun SYSTEM PRIVATE "${KUNLUN_XRE_DIR}/include")
set_source_files_properties(kunlun-xblas.cpp PROPERTIES COMPILE_OPTIONS "-isystem;${KUNLUN_XBLAS_DIR}/include")
set_source_files_properties(kunlun-xdnn.cpp  PROPERTIES COMPILE_OPTIONS "-isystem;${KUNLUN_XDNN_DIR}/include")
set(KUNLUN_LIBRARIES
    "${KUNLUN_SDK_ROOT}/libxpu_blas.so"
    "${KUNLUN_SDK_ROOT}/libxpuapi.so"
    "${KUNLUN_XRE_DIR}/so/libcudart.so"
    "${KUNLUN_XRE_DIR}/so/libxpurt.so")
target_link_libraries(ggml-kunlun PRIVATE ${KUNLUN_LIBRARIES})

if (IS_DIRECTORY "${KUNLUN_XBLAS_DIR}/dependency_so")
    if (BUILD_SHARED_LIBS)
        target_link_options(ggml-kunlun PRIVATE "LINKER:-rpath-link,${KUNLUN_XBLAS_DIR}/dependency_so")
    else()
        target_link_options(ggml-kunlun INTERFACE "LINKER:-rpath-link,${KUNLUN_XBLAS_DIR}/dependency_so")
    endif()
endif()

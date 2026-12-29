ggml_add_backend_library(ggml-zendnn
                         ggml-zendnn.cpp)

if (NOT DEFINED ZENDNN_ROOT OR ZENDNN_ROOT STREQUAL "")
    set(ZENDNN_ROOT "$ENV{ZENDNN_ROOT}")
endif()

if (BUILD_SHARED_LIBS)
    set(ZENDNN_SHARED_LIB ON)
    set(ZENDNN_ARCHIVE_LIB OFF)
else()
    set(ZENDNN_SHARED_LIB OFF)
    set(ZENDNN_ARCHIVE_LIB ON)
endif()

# Download and build ZenDNN if not provided
if (NOT ZENDNN_ROOT OR ZENDNN_ROOT STREQUAL "" OR ZENDNN_ROOT STREQUAL "OFF")
    message(STATUS "ZENDNN_ROOT not set. Automatically downloading and building ZenDNN...")
    message(STATUS "This will take several minutes on first build...")

    include(ExternalProject)

    # zendnn-2026-WW51, 2026-12-16; override with -DGGML_ZENDNN_GIT_REPOSITORY/_GIT_TAG if needed
    set(GGML_ZENDNN_GIT_REPOSITORY "https://github.com/amd/ZenDNN.git"
        CACHE STRING "ggml: ZenDNN git repository to download and build")
    set(GGML_ZENDNN_GIT_TAG "62f6f54928b58ffea2bcda7a798b764a1f237cae"
        CACHE STRING "ggml: ZenDNN git commit/tag to download and build")
    message(STATUS "ZenDNN source: ${GGML_ZENDNN_GIT_REPOSITORY} @ ${GGML_ZENDNN_GIT_TAG}")

    set(ZENDNN_PREFIX      ${CMAKE_BINARY_DIR}/_deps/zendnn-prefix)
    set(ZENDNN_SOURCE_DIR  ${ZENDNN_PREFIX}/src/zendnn)
    set(ZENDNN_BUILD_DIR   ${ZENDNN_PREFIX}/build)
    set(ZENDNN_INSTALL_DIR ${ZENDNN_BUILD_DIR}/install)

    ExternalProject_Add(
        zendnn
        GIT_REPOSITORY ${GGML_ZENDNN_GIT_REPOSITORY}
        GIT_TAG        ${GGML_ZENDNN_GIT_TAG}
        PREFIX      ${ZENDNN_PREFIX}
        SOURCE_DIR  ${ZENDNN_SOURCE_DIR}
        BINARY_DIR  ${ZENDNN_BUILD_DIR}
        CMAKE_ARGS
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_INSTALL_PREFIX=${ZENDNN_INSTALL_DIR}
            -DZENDNNL_BUILD_EXAMPLES=OFF
            -DZENDNNL_BUILD_DOXYGEN=OFF
            -DZENDNNL_BUILD_GTEST=OFF
            -DZENDNNL_BUILD_BENCHDNN=OFF
            -DZENDNNL_DEPENDS_FBGEMM=OFF
            -DZENDNNL_LIB_BUILD_ARCHIVE=${ZENDNN_ARCHIVE_LIB}
            -DZENDNNL_LIB_BUILD_SHARED=${ZENDNN_SHARED_LIB}
            -DZENDNNL_DEPENDS_AOCLDLP=ON
            -DZENDNNL_DEPENDS_ONEDNN=OFF
        BUILD_COMMAND   ${CMAKE_COMMAND} --build ${ZENDNN_BUILD_DIR} --target zendnnl
        INSTALL_COMMAND ${CMAKE_COMMAND} --build ${ZENDNN_BUILD_DIR} --target install
        BUILD_ALWAYS OFF
        LOG_DOWNLOAD ON
        LOG_CONFIGURE ON
        LOG_BUILD ON
        LOG_INSTALL ON
    )

    add_dependencies(ggml-zendnn zendnn)
    set(ZENDNN_ROOT ${ZENDNN_INSTALL_DIR})
    message(STATUS "ZenDNN will be built to: ${ZENDNN_ROOT}")
else()
    message(STATUS "Using custom ZenDNN installation at: ${ZENDNN_ROOT}")
endif()

target_include_directories(ggml-zendnn PRIVATE
    ${ZENDNN_ROOT}/zendnnl/include
    ${ZENDNN_ROOT}/deps/json/include
    ${ZENDNN_ROOT}/deps/aoclutils/include
    ${ZENDNN_ROOT}/deps/aocldlp/include)

if (ZENDNN_SHARED_LIB)
    target_link_directories(ggml-zendnn PRIVATE ${ZENDNN_ROOT}/zendnnl/lib)
    target_link_libraries(ggml-zendnn PRIVATE zendnnl)
elseif (ZENDNN_ARCHIVE_LIB)
    # AOCL-DLP registers its kernels in static constructors, so link the whole archive
    target_link_libraries(ggml-zendnn PRIVATE
        ${ZENDNN_ROOT}/zendnnl/lib/libzendnnl_archive.a
        ${ZENDNN_ROOT}/deps/aoclutils/${CMAKE_INSTALL_LIBDIR}/libaoclutils.a
        ${ZENDNN_ROOT}/deps/aoclutils/${CMAKE_INSTALL_LIBDIR}/libau_cpuid.a
        -Wl,--whole-archive,${ZENDNN_ROOT}/deps/aocldlp/lib/libaocl-dlp.a,--no-whole-archive)
endif()

# a custom ZenDNN install can still have oneDNN
if (EXISTS ${ZENDNN_ROOT}/deps/onednn)
    target_include_directories(ggml-zendnn PRIVATE ${ZENDNN_ROOT}/deps/onednn/include)
    if (ZENDNN_ARCHIVE_LIB)
        target_link_libraries(ggml-zendnn PRIVATE ${ZENDNN_ROOT}/deps/onednn/${CMAKE_INSTALL_LIBDIR}/libdnnl.a)
    endif()
endif()

target_link_libraries(ggml-zendnn PRIVATE m pthread)

# ZenDNN runs on OpenMP, also when ggml is built without it
if (GGML_OPENMP_ENABLED)
    target_link_libraries(ggml-zendnn PRIVATE ${GGML_OPENMP_TARGET_CXX})
else()
    find_package(OpenMP REQUIRED)
    target_link_libraries(ggml-zendnn PRIVATE OpenMP::OpenMP_CXX)
endif()

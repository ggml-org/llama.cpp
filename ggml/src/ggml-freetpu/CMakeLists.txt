if (DEFINED FREETPU_ROOT)
    message(STATUS "freetpu: using FREETPU_ROOT override: ${FREETPU_ROOT}")
    set(FREETPU_HINT "${FREETPU_ROOT}")
    set(FREETPU_FIND_ARGS NO_CMAKE_FIND_ROOT_PATH)
else()
    set(FREETPU_HINT "")
    set(FREETPU_FIND_ARGS "")
endif()

find_path(FREETPU_INCLUDE
          NAMES freetpu.h
          HINTS ${FREETPU_HINT} /usr /usr/local
          PATH_SUFFIXES include
          ${FREETPU_FIND_ARGS})
if (FREETPU_INCLUDE)
    message(STATUS "freetpu: found include: ${FREETPU_INCLUDE}")
else()
    message(FATAL_ERROR "freetpu: include directory not found, please set FREETPU_ROOT to the proper path if necessary")
endif()

find_library(FREETPU_LIB
             NAMES freetpu
             HINTS ${FREETPU_HINT} /usr /usr/local
             PATH_SUFFIXES lib lib64
             ${FREETPU_FIND_ARGS})
if (FREETPU_LIB)
    message(STATUS "freetpu: found library: ${FREETPU_LIB}")
else()
    message(FATAL_ERROR "freetpu: library not found, please set FREETPU_ROOT to the proper path if necessary")
endif()

file(GLOB GGML_SOURCES_FREETPU "*.c" "*.cpp")
file(GLOB GGML_HEADERS_FREETPU "*.h" "*.hpp")

ggml_add_backend_library(ggml-freetpu ${GGML_HEADERS_FREETPU} ${GGML_SOURCES_FREETPU})
target_link_libraries(ggml-freetpu PRIVATE ${FREETPU_LIB})
target_include_directories(ggml-freetpu PRIVATE ${FREETPU_INCLUDE})

target_compile_definitions(ggml-freetpu PRIVATE GGML_USE_FREETPU)

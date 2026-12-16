set(TARGET vendor-wuffs)

llama_add_compile_flags()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(VENDOR_SRCS
    wuffs-v0.4-impl.c
)

add_library(${TARGET} STATIC
    wuffs-image.c
    ${VENDOR_SRCS}
)
add_library(vendor::wuffs ALIAS ${TARGET})

set_target_properties(${TARGET} PROPERTIES C_VISIBILITY_PRESET hidden)

target_include_directories(${TARGET} PUBLIC ..)
target_compile_features(${TARGET} PRIVATE c_std_11)

# disable warnings in 3rd party code, but keep them for wuffs-image.c
if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set(NO_WARN_FLAG /w)
else()
    set(NO_WARN_FLAG -w)
endif()
set_source_files_properties(${VENDOR_SRCS} PROPERTIES COMPILE_OPTIONS ${NO_WARN_FLAG})

license_add_file("Wuffs" "LICENSE")

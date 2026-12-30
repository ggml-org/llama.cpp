include(hrx.cmake)

include(loomb.cmake)

file(GLOB GGML_HRX_SOURCES CONFIGURE_DEPENDS "*.cpp" "ops/*.cpp")
file(GLOB GGML_HRX_HEADERS CONFIGURE_DEPENDS "*.h")

ggml_add_backend_library(ggml-hrx
    ${GGML_HRX_HEADERS}
    ${GGML_HRX_SOURCES}
    "${GGML_HRX_KERNELS_H}"
    ../../include/ggml-hrx.h
)

set(GGML_HRX_LIBRARIES libhrx_src_libhrx_hrx_static loom::binding::c::loomc loom::binding::c::target::amdgpu)
target_link_libraries(ggml-hrx PRIVATE ${GGML_HRX_LIBRARIES})
target_include_directories(ggml-hrx PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>")
target_compile_features(ggml-hrx PUBLIC cxx_std_17)

if (NOT GGML_BACKEND_DL AND NOT CMAKE_CROSSCOMPILING)
    # Reuse the backend objects so the registry can reference private op handlers.
    add_executable(ggml-hrx-kernel-doc dev_doc/kernel-inventory.cpp $<TARGET_OBJECTS:ggml-hrx>)
    target_link_libraries(ggml-hrx-kernel-doc PRIVATE ggml-base ${GGML_HRX_LIBRARIES})
    target_include_directories(ggml-hrx-kernel-doc PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_features(ggml-hrx-kernel-doc PRIVATE cxx_std_17)

    # Release archives can include everything in bin. Keep the build tool separate.
    set_target_properties(ggml-hrx-kernel-doc PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tools")

    set(inventory "${CMAKE_CURRENT_BINARY_DIR}/kernel-inventory.md")
    add_custom_command(
        OUTPUT "${inventory}"
        # Because this is outside of bin, Windows needs PATH to find ggml-base.dll. Linux uses the build RPATH set in the executable.
        COMMAND "${CMAKE_COMMAND}" -E env --modify "PATH=path_list_prepend:$<TARGET_FILE_DIR:ggml-base>"
                "$<TARGET_FILE:ggml-hrx-kernel-doc>" "${inventory}"
        DEPENDS ggml-hrx-kernel-doc
        VERBATIM)

    # Include the comparison in the default build so HRX CI fails when the checked-in inventory is stale.
    add_custom_target(ggml-hrx-check-kernel-doc ALL
        COMMAND "${CMAKE_COMMAND}" -E compare_files --ignore-eol "${inventory}" "${CMAKE_CURRENT_SOURCE_DIR}/dev_doc/kernel-inventory.md"
        DEPENDS "${inventory}"
        COMMENT "Checking the HRX kernel inventory against dev_doc/kernel-inventory.md"
        VERBATIM)
endif()

set(TARGET ggml-metal-tuning)

add_executable(${TARGET} main.cpp bench.cpp fa-vec.cpp)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)

if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(GGML_METAL_TUNING_BUNDLE_ID "org.ggml.metal-tuning" CACHE STRING "Bundle identifier for the iOS tuner")
    target_sources(${TARGET} PRIVATE ios.mm)
    target_compile_definitions(${TARGET} PRIVATE GGML_METAL_TUNING_IOS)
    set_source_files_properties(ios.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(${TARGET} PRIVATE "-framework UIKit" "-framework Foundation")
    set_target_properties(${TARGET} PROPERTIES
        EXCLUDE_FROM_ALL TRUE
        MACOSX_BUNDLE TRUE
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/ios.plist.in"
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${GGML_METAL_TUNING_BUNDLE_ID}"
    )
elseif (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

if (LLAMA_BUILD_TESTS)
    add_executable(test-metal-tuning test-metal-tuning.cpp bench.cpp fa-vec.cpp)
    target_link_libraries(test-metal-tuning PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(test-metal-tuning PRIVATE cxx_std_17)
    target_include_directories(test-metal-tuning PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
    add_test(NAME test-metal-tuning COMMAND test-metal-tuning)
    set_property(TEST test-metal-tuning PROPERTY LABELS main)
endif()

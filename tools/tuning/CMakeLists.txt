set(TARGET ggml-metal-tuning)

add_executable(${TARGET} main.cpp bench.cpp fa-vec.cpp mma-rows.cpp)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)

if(LLAMA_TOOLS_INSTALL)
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

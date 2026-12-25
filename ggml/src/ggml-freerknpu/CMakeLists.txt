find_package(freerknpu 0.3.0 CONFIG REQUIRED)

ggml_add_backend_library(ggml-freerknpu ggml-freerknpu.cpp)
target_link_libraries(ggml-freerknpu PRIVATE freerknpu::freerknpu)

if (GGML_OPENMP_ENABLED)
    target_compile_definitions(ggml-freerknpu PRIVATE GGML_USE_OPENMP)
    target_link_libraries(ggml-freerknpu PRIVATE ${GGML_OPENMP_TARGET_CXX})
endif()

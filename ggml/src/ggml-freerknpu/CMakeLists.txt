find_package(freerknpu 0.2.1 EXACT CONFIG REQUIRED)

ggml_add_backend_library(ggml-freerknpu ggml-freerknpu.cpp)
target_link_libraries(ggml-freerknpu PRIVATE freerknpu::freerknpu)

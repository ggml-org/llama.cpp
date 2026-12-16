add_subdirectory(${PROJECT_SOURCE_DIR}/ui/apps/chat ${CMAKE_CURRENT_BINARY_DIR}/ui)

add_library(agent-native STATIC agent-native.cpp agent-native.h)
target_include_directories(agent-native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_compile_features(agent-native PRIVATE cxx_std_17)
target_link_libraries(agent-native PRIVATE llama-ui cpp-httplib)
add_dependencies(agent-native llama-ui-assets)
set_target_properties(agent-native PROPERTIES POSITION_INDEPENDENT_CODE ON)

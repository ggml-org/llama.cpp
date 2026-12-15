cmake_minimum_required(VERSION 3.14)

# standalone build for now:
#   cmake -S tools/agent -B build-agent && cmake --build build-agent
#   emcmake cmake -S tools/agent -B build-agent-wasm && cmake --build build-agent-wasm   (core only)
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(llama-agent C CXX)
    if (NOT EMSCRIPTEN)
        set(LLAMA_BUILD_COMMON ON)
        set(LLAMA_BUILD_TOOLS ON)
        set(LLAMA_BUILD_SERVER ON)
        add_subdirectory(../.. llama EXCLUDE_FROM_ALL)
    endif()
endif()

set(AGENT_VENDOR_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../vendor)

# agent-core: the loop, shared by the native and the wasm build
# it must not use platform APIs (files, processes, network, threads) or std::regex: the host does all I/O
set(AGENT_CORE_FORBIDDEN "filesystem|fstream|cstdio|stdio.h|thread|regex|unistd.h|windows.h|sys/.*")
foreach(f agent-core.h agent-core.cpp)
    file(STRINGS ${f} includes REGEX "#include [<\"](${AGENT_CORE_FORBIDDEN})[>\"]")
    if (includes)
        message(FATAL_ERROR "${f}: ${includes}: agent-core must not use platform APIs, the host does all I/O")
    endif()
endforeach()

add_library(agent-core STATIC agent-core.cpp)
target_include_directories(agent-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${AGENT_VENDOR_DIR})
target_compile_features(agent-core PUBLIC cxx_std_17)

add_executable(test-agent-core tests/test-agent-core.cpp)
target_link_libraries(test-agent-core PRIVATE agent-core)

if (EMSCRIPTEN)
    target_compile_options(agent-core PUBLIC -fwasm-exceptions)
    target_link_options(agent-core INTERFACE -fwasm-exceptions)

    add_executable(agent-core-wasm agent-core.cpp)
    target_include_directories(agent-core-wasm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${AGENT_VENDOR_DIR})
    target_compile_features(agent-core-wasm PRIVATE cxx_std_17)
    target_compile_options(agent-core-wasm PRIVATE -fwasm-exceptions -Oz)
    target_link_options(agent-core-wasm PRIVATE
        -fwasm-exceptions -Oz
        -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=web,worker,node
        -sALLOW_MEMORY_GROWTH=1
        "-sEXPORTED_FUNCTIONS=['_agent_init','_agent_free','_agent_push','_agent_tick','_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['HEAP32','HEAPU8','UTF8ToString','stringToNewUTF8']")
    set_target_properties(agent-core-wasm PROPERTIES OUTPUT_NAME agent-core SUFFIX ".mjs")
else()
    find_package(Threads REQUIRED)

    add_library(agent-native STATIC agent-native.cpp agent-native-mcp.cpp agent-native-sessions.cpp)
    set_target_properties(agent-core agent-native PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(agent-native PUBLIC agent-core Threads::Threads cpp-httplib PRIVATE llama-common)

    if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        add_executable(agent-demo agent-demo.cpp)
        target_include_directories(agent-demo PRIVATE ../cli)
        target_link_libraries(agent-demo PRIVATE llama-server-impl agent-native)
    endif()

    if (LLAMA_SUBPROCESS)
        add_executable(test-agent-native tests/test-agent-native.cpp)
        target_link_libraries(test-agent-native PRIVATE agent-native)
        add_executable(test-agent-sessions tests/test-agent-sessions.cpp)
        target_link_libraries(test-agent-sessions PRIVATE agent-native)
    endif()
endif()

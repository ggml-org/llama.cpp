# mtmd needs these even when common is not built
add_subdirectory(hash)
add_subdirectory(miniaudio)
add_subdirectory(nlohmann)
add_subdirectory(sheredom)
add_subdirectory(stb)

# only used by common
if (LLAMA_BUILD_COMMON)
    add_subdirectory(cpp-httplib)

    if (MINGW)
        # cpp-httplib calls CreateFile2, which mingw-w64 declares only for
        # _WIN32_WINNT >= 0x0602. Distributions that default to the Windows 7
        # value fail to compile it. Raise the floor for this target only, so the
        # rest of the build keeps whatever the toolchain or the user chose.
        target_compile_definitions(cpp-httplib PUBLIC _WIN32_WINNT=0x0A00)
    endif()
endif()

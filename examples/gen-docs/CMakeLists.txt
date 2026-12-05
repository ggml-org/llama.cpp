set(TARGET llama-gen-docs)
add_executable(${TARGET} gen-docs.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_BUILD_MANPAGES)
    if (CMAKE_CROSSCOMPILING)
        message(FATAL_ERROR "LLAMA_BUILD_MANPAGES is not supported when cross-compiling")
    endif()

    include(GNUInstallDirs)

    set(MAN_DIR   ${CMAKE_CURRENT_BINARY_DIR}/man1)
    set(MAN_PAGES ${MAN_DIR}/llama-cli.1 ${MAN_DIR}/llama-completion.1 ${MAN_DIR}/llama-server.1)

    add_custom_command(
        OUTPUT  ${MAN_PAGES}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${MAN_DIR}
        # libs may have no build rpath (CMAKE_SKIP_BUILD_RPATH), so point the loader at them
        COMMAND ${CMAKE_COMMAND} -E env
            "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:llama>"
            "DYLD_LIBRARY_PATH=$<TARGET_FILE_DIR:llama>"
            $<TARGET_FILE:${TARGET}> --man ${MAN_DIR}
        DEPENDS ${TARGET}
        COMMENT "Generating man pages")
    add_custom_target(llama-man-pages ALL DEPENDS ${MAN_PAGES})

    install(FILES ${MAN_PAGES} DESTINATION ${CMAKE_INSTALL_MANDIR}/man1)
endif()

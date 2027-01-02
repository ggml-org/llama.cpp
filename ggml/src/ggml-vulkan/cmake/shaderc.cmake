include(ExternalProject)

set(GGML_VULKAN_SHADERC_SOURCE_DIR "" CACHE PATH "Use a local Shaderc checkout with its third_party dependencies")

function(ggml_vk_add_shaderc)
    if (GGML_VULKAN_USE_SYSTEM_SHADERC)
        if (GGML_VULKAN_SHADERC_SOURCE_DIR)
            message(FATAL_ERROR "GGML_VULKAN_USE_SYSTEM_SHADERC and GGML_VULKAN_SHADERC_SOURCE_DIR are mutually exclusive")
        endif()

        find_package(PkgConfig REQUIRED)
        pkg_check_modules(SHADERC REQUIRED IMPORTED_TARGET GLOBAL shaderc)

        add_library(ggml-vulkan::shaderc INTERFACE IMPORTED GLOBAL)
        target_link_libraries(ggml-vulkan::shaderc INTERFACE PkgConfig::SHADERC)

        pkg_check_modules(SPIRV_HEADERS QUIET IMPORTED_TARGET GLOBAL SPIRV-Headers)
        if (TARGET PkgConfig::SPIRV_HEADERS)
            target_link_libraries(ggml-vulkan::shaderc INTERFACE PkgConfig::SPIRV_HEADERS)
        endif()

        if (GGML_VULKAN_VALIDATE)
            pkg_check_modules(SPIRV_TOOLS REQUIRED IMPORTED_TARGET GLOBAL SPIRV-Tools)
            target_link_libraries(ggml-vulkan::shaderc INTERFACE PkgConfig::SPIRV_TOOLS)
        endif()
        return()
    endif()

    set(build_dir "${CMAKE_BINARY_DIR}/vk-shaderc")

    # The private configure needs the target toolchain even when the shader metadata generator uses the host toolchain.
    set(settings CMAKE_TOOLCHAIN_FILE CMAKE_BUILD_TYPE CMAKE_CONFIGURATION_TYPES CMAKE_MAKE_PROGRAM
        CMAKE_SYSROOT CMAKE_OSX_SYSROOT CMAKE_OSX_ARCHITECTURES CMAKE_OSX_DEPLOYMENT_TARGET CMAKE_MSVC_RUNTIME_LIBRARY
        CMAKE_ANDROID_ARCH_ABI CMAKE_ANDROID_NDK CMAKE_AR CMAKE_RANLIB CMAKE_LINKER CMAKE_LINKER_TYPE
        CMAKE_TRY_COMPILE_TARGET_TYPE GGML_VULKAN_SHADERC_SOURCE_DIR)
    if (CMAKE_CROSSCOMPILING)
        list(APPEND settings CMAKE_SYSTEM_NAME CMAKE_SYSTEM_PROCESSOR CMAKE_SYSTEM_VERSION)
    endif()
    # Toolchain files list the variables that nested builds need in CMAKE_TRY_COMPILE_PLATFORM_VARIABLES, such as ANDROID_STL or VCPKG_TARGET_TRIPLET.
    list(APPEND settings ${CMAKE_TRY_COMPILE_PLATFORM_VARIABLES} CMAKE_FIND_ROOT_PATH CMAKE_FIND_ROOT_PATH_MODE_PROGRAM
        CMAKE_FIND_ROOT_PATH_MODE_LIBRARY CMAKE_FIND_ROOT_PATH_MODE_INCLUDE CMAKE_FIND_ROOT_PATH_MODE_PACKAGE)
    foreach(lang IN ITEMS C CXX)
        list(APPEND settings CMAKE_${lang}_COMPILER CMAKE_${lang}_COMPILER_TARGET CMAKE_${lang}_COMPILER_EXTERNAL_TOOLCHAIN
            CMAKE_${lang}_COMPILER_LAUNCHER)
    endforeach()
    foreach(flags IN ITEMS CMAKE_C_FLAGS CMAKE_CXX_FLAGS CMAKE_EXE_LINKER_FLAGS CMAKE_STATIC_LINKER_FLAGS)
        list(APPEND settings ${flags})
        foreach(config IN ITEMS ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
            string(TOUPPER "${config}" upper)
            list(APPEND settings ${flags}_${upper})
        endforeach()
    endforeach()
    # Clear any previous CRT override before loading the parent's current settings.
    set(cache "unset(CMAKE_MSVC_RUNTIME_LIBRARY CACHE)\n")
    foreach(var IN LISTS settings)
        if (DEFINED ${var})
            string(APPEND cache "set(${var} [==[${${var}}]==] CACHE STRING \"\" FORCE)\n")
        endif()
    endforeach()
    set(init "${CMAKE_CURRENT_BINARY_DIR}/shaderc-toolchain.cmake")
    file(CONFIGURE OUTPUT "${init}" CONTENT "${cache}" @ONLY)

    set(archive "${CMAKE_STATIC_LIBRARY_PREFIX}shaderc_combined${CMAKE_STATIC_LIBRARY_SUFFIX}")
    ExternalProject_Add(ggml-vulkan-shaderc-build
        SOURCE_DIR "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaderc"
        BINARY_DIR "${build_dir}"
        CMAKE_ARGS -C "${init}" "-DGGML_VK_SHADERC_ARCHIVE_PREFIX:STRING=${CMAKE_STATIC_LIBRARY_PREFIX}"
        BUILD_BYPRODUCTS "${build_dir}/lib/$<CONFIG>/${archive}"
        BUILD_ALWAYS TRUE
        INSTALL_COMMAND "")
    ExternalProject_Add_Step(ggml-vulkan-shaderc-build toolchain DEPENDS "${init}" DEPENDERS configure INDEPENDENT TRUE)

    add_library(ggml-vulkan::shaderc STATIC IMPORTED)
    add_dependencies(ggml-vulkan::shaderc ggml-vulkan-shaderc-build)
    file(MAKE_DIRECTORY "${build_dir}/include")
    set_target_properties(ggml-vulkan::shaderc PROPERTIES
        INTERFACE_LINK_LIBRARIES Threads::Threads
        INTERFACE_INCLUDE_DIRECTORIES "${build_dir}/include"
        IMPORTED_LOCATION "${build_dir}/lib/${CMAKE_BUILD_TYPE}/${archive}")
    if (NOT BUILD_SHARED_LIBS AND NOT GGML_BACKEND_DL AND NOT GGML_VULKAN_SHADERC_SHARED)
        install(FILES "$<TARGET_FILE:ggml-vulkan::shaderc>" DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            RENAME "${CMAKE_STATIC_LIBRARY_PREFIX}ggml-vulkan-shaderc-combined${CMAKE_STATIC_LIBRARY_SUFFIX}")
    endif()
    foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
        string(TOUPPER "${config}" upper)
        set_property(TARGET ggml-vulkan::shaderc PROPERTY IMPORTED_LOCATION_${upper} "${build_dir}/lib/${config}/${archive}")
    endforeach()
endfunction()

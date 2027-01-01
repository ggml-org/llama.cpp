#!/usr/bin/env bash
#  MIT license
#  Copyright (C) 2024 Intel Corporation
#  SPDX-License-Identifier: MIT

print_usage() {
    echo "Usage: ./build.sh [ssl|no-ssl] [no-xmx] [--aot aot_flags] [--all|--test|--publish] [--help]"
    echo ""
    echo "Options:"
    echo "  ssl     Build with OpenSSL (default)"
    echo "  no-ssl  Build without OpenSSL"
    echo "  no-xmx  Disable XMX (DPAS) support"
    echo "  --aot   Set SYCL AOT device architecture, e.g. arl-h,acm-g10,bmg-g21 or bmg-g21"
    echo "  --all  Build the default configuration, then publish"
    echo "  --test  Build only the default non-publish configuration (default)"
    echo "  --publish  Build only publish/bin/llama with static llama.cpp libraries"
    echo "             Requires glibc 2.39 or older and Intel oneAPI runtime libraries"
    echo "  --help  Print this help message"
}

SSL=ON
AOT_FLAGS=""
SYCL_SUPPORT_XMX=ON
BUILD_MODE=test

while [[ $# -gt 0 ]]; do
    case "$1" in
        --help)
            print_usage
            exit 0
            ;;
        ssl)
            SSL=ON
            shift
            ;;
        no-ssl)
            SSL=OFF
            shift
            ;;
        no-xmx)
            SYCL_SUPPORT_XMX=OFF
            shift
            ;;
        --publish)
            BUILD_MODE=publish
            shift
            ;;
        --all)
            BUILD_MODE=all
            shift
            ;;
        --test)
            BUILD_MODE=test
            shift
            ;;
        --aot)
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "Error: --aot requires aot_flags"
                print_usage
                exit 1
            fi
            AOT_FLAGS="$2"
            shift 2
            ;;
        *)
            echo "Error: unknown option '$1'"
            print_usage
            exit 1
            ;;
    esac
done

build_publish() {
    GLIBC_VERSION=$(getconf GNU_LIBC_VERSION 2>/dev/null) || {
        echo "Error: --publish requires a Linux glibc build environment" >&2
        exit 1
    }
    GLIBC_VERSION=${GLIBC_VERSION#glibc }
    if [[ ! "$GLIBC_VERSION" =~ ^[0-9]+\.[0-9]+$ ]] || [[ "$(printf '%s\n' 2.39 "$GLIBC_VERSION" | sort -V | tail -n 1)" != 2.39 ]]; then
        echo "Error: --publish requires glibc 2.39 or older; build on Ubuntu 24.04 or older" >&2
        exit 1
    fi

    mkdir -p publish || exit 1
    cd publish || exit 1
    if [[ "${SETVARS_COMPLETED:-}" != 1 ]]; then
        source /opt/intel/oneapi/setvars.sh --force || exit 1
    fi
    cmake -U OPENSSL_SSL_LIBRARY -U OPENSSL_CRYPTO_LIBRARY .. \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$PWD/bin" \
        -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF \
        -DGGML_NATIVE=OFF -DGGML_SYCL=ON -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_DNN=ON \
        -DCMAKE_CXX_FLAGS="-fsycl-unnamed-lambda" -DCMAKE_EXE_LINKER_FLAGS="-fsycl-unnamed-lambda" \
        -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
        -DGGML_SYCL_SUPPORT_XMX="$SYCL_SUPPORT_XMX" \
        -DGGML_SYCL_DEVICE_ARCH="$AOT_FLAGS" \
        -DMKL_LINK=dynamic -DMKL_SYCL_LINK=dynamic -DLLAMA_OPENSSL="$SSL" \
        -DOPENSSL_USE_STATIC_LIBS=TRUE -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=ON || exit 1
    if [[ "$SSL" == ON ]] && { ! grep -Eq '^OPENSSL_SSL_LIBRARY:FILEPATH=.+\.a$' CMakeCache.txt || ! grep -Eq '^OPENSSL_CRYPTO_LIBRARY:FILEPATH=.+\.a$' CMakeCache.txt || ! grep -q '^OPENSSL_VERSION_SUPPORTED:INTERNAL=1$' CMakeCache.txt; }; then
        echo "Error: --publish with SSL requires supported static OpenSSL libraries" >&2
        exit 1
    fi
    BUILD_JOBS=$((($(nproc) + 1) / 2))
    cmake --build . --config Release --target llama-app -j"$BUILD_JOBS" || exit 1
    GLIBC_REQUIRED=$(objdump -T bin/llama | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' | sed 's/GLIBC_//' | sort -Vu | tail -n 1)
    if [[ -z "$GLIBC_REQUIRED" ]] || [[ "$(printf '%s\n' 2.39 "$GLIBC_REQUIRED" | sort -V | tail -n 1)" != 2.39 ]]; then
        echo "Error: published llama requires an unsupported glibc version: ${GLIBC_REQUIRED:-unknown}" >&2
        exit 1
    fi
    DEPENDENCIES=$(ldd bin/llama) || exit 1
    if grep -Eq 'lib(llama|ggml|mtmd|common|server-context)([-.]|$)' <<< "$DEPENDENCIES"; then
        echo "Error: published llama depends on a llama.cpp shared library" >&2
        exit 1
    fi
    if grep -q 'not found' <<< "$DEPENDENCIES"; then
        echo "Error: published llama has missing shared libraries" >&2
        printf '%s\n' "$DEPENDENCIES" >&2
        exit 1
    fi
    ONEAPI_PREFIX=$(readlink -f "${ONEAPI_ROOT:-/opt/intel/oneapi}") || exit 1
    RUNTIME_LIBRARIES=()
    collect_runtime_libraries() {
        local LIBRARY ARROW LIBRARY_PATH REST
        while read -r LIBRARY ARROW LIBRARY_PATH REST; do
            if [[ "$ARROW" == '=>' && "$LIBRARY_PATH" == /* ]]; then
                case "$(readlink -f "$LIBRARY_PATH")" in
                    "$ONEAPI_PREFIX/"* ) RUNTIME_LIBRARIES+=("$LIBRARY_PATH:$LIBRARY") ;;
                    * ) [[ "$LIBRARY" == libze_loader.so* ]] && RUNTIME_LIBRARIES+=("$LIBRARY_PATH:$LIBRARY") ;;
                esac
            fi
        done <<< "$1"
    }
    collect_runtime_libraries "$DEPENDENCIES"
    RUNTIME_PLUGINS=()
    if [[ ! -f "${CMPLR_ROOT}/lib/libur_adapter_level_zero.so.0" && ! -f "${CMPLR_ROOT}/lib/libur_adapter_level_zero_v2.so.0" ]]; then
        echo "Error: oneAPI Level Zero adapter not found in ${CMPLR_ROOT}/lib" >&2
        exit 1
    fi
    for LIBRARY_PATH in "${CMPLR_ROOT}/lib/libur_adapter_level_zero.so.0" "${CMPLR_ROOT}/lib/libur_adapter_level_zero_v2.so.0" "${CMPLR_ROOT}/lib/libsycl-jit.so"; do
        if [[ -f "$LIBRARY_PATH" ]]; then
            RUNTIME_PLUGINS+=("$LIBRARY_PATH")
        fi
    done
    IFS=: read -ra LIBRARY_DIRS <<< "$LD_LIBRARY_PATH"
    for LIBRARY in libtbbmalloc.so.2 libtcm.so.1; do
        for LIBRARY_DIR in "${LIBRARY_DIRS[@]}"; do
            LIBRARY_PATH="$LIBRARY_DIR/$LIBRARY"
            if [[ -f "$LIBRARY_PATH" && "$(readlink -f "$LIBRARY_PATH")" == "$ONEAPI_PREFIX/"* ]]; then
                RUNTIME_PLUGINS+=("$LIBRARY_PATH")
                break
            fi
        done
    done
    for LIBRARY_PATH in "${RUNTIME_PLUGINS[@]}"; do
        RUNTIME_LIBRARIES+=("$LIBRARY_PATH:${LIBRARY_PATH##*/}")
        PLUGIN_DEPENDENCIES=$(ldd "$LIBRARY_PATH") || exit 1
        if grep -q 'not found' <<< "$PLUGIN_DEPENDENCIES"; then
            echo "Error: $LIBRARY_PATH has missing shared libraries" >&2
            printf '%s\n' "$PLUGIN_DEPENDENCIES" >&2
            exit 1
        fi
        collect_runtime_libraries "$PLUGIN_DEPENDENCIES"
    done
    mkdir -p bin/oneapi_lib || exit 1
    for LIBRARY in "${RUNTIME_LIBRARIES[@]}"; do
        LIBRARY_PATH=${LIBRARY%:*}
        LIBRARY_NAME=${LIBRARY##*:}
        rm -f -- "bin/$LIBRARY_NAME" || exit 1
        if [[ ! "$LIBRARY_PATH" -ef "bin/oneapi_lib/$LIBRARY_NAME" ]]; then
            cp -L -- "$LIBRARY_PATH" "bin/oneapi_lib/$LIBRARY_NAME" || exit 1
        fi
    done
    echo "Published binary: publish/bin/llama"
    echo "Intel runtime libraries: publish/bin/oneapi_lib"
    echo "Required glibc: $GLIBC_REQUIRED"
    printf '%s\n' "$DEPENDENCIES"
    cd .. || exit 1
}

build_test() {
    mkdir -p build
    cd build || exit 1
    source /opt/intel/oneapi/setvars.sh --force || exit 1

    cmake .. -DCMAKE_BUILD_TYPE= -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$PWD/bin" \
        -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=OFF -DGGML_NATIVE=OFF \
        -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
        -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_DNN=ON \
        -DCMAKE_CXX_FLAGS="-fsycl-unnamed-lambda" -DCMAKE_EXE_LINKER_FLAGS="-fsycl-unnamed-lambda" \
        -DGGML_SYCL_SUPPORT_XMX="$SYCL_SUPPORT_XMX" -DGGML_SYCL_DEVICE_ARCH="$AOT_FLAGS" \
        -DMKL_LINK=dynamic -DMKL_SYCL_LINK=dynamic -DLLAMA_OPENSSL="$SSL" -DOPENSSL_USE_STATIC_LIBS=FALSE \
        -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_COMMON=ON \
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=ON || exit 1

    #build example/main
    #cmake --build . --config Release --target main

    #build example/llama-bench
    #cmake --build . --config Release --target llama-bench

    #build all binary
    BUILD_JOBS=$((($(nproc) + 1) / 2))
    echo "cmake --build . --config Release -j$BUILD_JOBS -v"
    cmake --build . --config Release -j"$BUILD_JOBS" -v || exit 1
    cd .. || exit 1
}

if [[ "$BUILD_MODE" == publish ]]; then
    build_publish
fi

if [[ "$BUILD_MODE" == test ]]; then
    build_test
fi

if [[ "$BUILD_MODE" == all ]]; then
    build_test
    build_publish
fi

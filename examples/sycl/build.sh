#!/usr/bin/env bash
#  MIT license
#  Copyright (C) 2024 Intel Corporation
#  SPDX-License-Identifier: MIT

print_usage() {
    echo "Usage: ./build.sh [ssl|no-ssl] [no-xmx] [--aot aot_flags] [--help]"
    echo ""
    echo "Options:"
    echo "  ssl     Build with OpenSSL (default)"
    echo "  no-ssl  Build without OpenSSL"
    echo "  no-xmx  Disable XMX (DPAS) support"
    echo "  --aot   Set SYCL AOT device architecture, e.g. arl-h,acm-g10,bmg-g21 or bmg-g21"
    echo "  --help  Print this help message"
}

SSL=ON
AOT_FLAGS=""
SYCL_SUPPORT_XMX=ON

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

AOT_OPTION=()
if [[ -n "$AOT_FLAGS" ]]; then
    AOT_OPTION=("-DGGML_SYCL_DEVICE_ARCH=$AOT_FLAGS")
fi

mkdir -p build
cd build
source /opt/intel/oneapi/setvars.sh

printf 'cmake .. -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_SUPPORT_XMX=%s -DLLAMA_OPENSSL=%s' "$SYCL_SUPPORT_XMX" "$SSL"
if [[ ${#AOT_OPTION[@]} -gt 0 ]]; then
    printf ' %s' "${AOT_OPTION[@]}"
fi
echo
cmake .. -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_SUPPORT_XMX="$SYCL_SUPPORT_XMX" -DLLAMA_OPENSSL="$SSL" "${AOT_OPTION[@]}"

#build example/main
#cmake --build . --config Release --target main

#build example/llama-bench
#cmake --build . --config Release --target llama-bench

#build all binary
BUILD_JOBS=$((($(nproc) + 1) / 2))
echo "cmake --build . --config Release -j$BUILD_JOBS -v"
cmake --build . --config Release -j"$BUILD_JOBS" -v

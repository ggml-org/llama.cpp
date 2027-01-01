# llama.cpp/example/sycl

This example program provides the tools for llama.cpp for SYCL on Intel GPU.

## Publish the unified binary

From the repository root, build on Ubuntu 24.04 or another glibc 2.39-or-older Linux environment with oneAPI and static OpenSSL development libraries installed:

```sh
./examples/sycl/build.sh --publish
```

With no mode option, the script builds only the default configuration, the same as `--test`. Use `--all` to build the default configuration and then the publish binary; it stops if either build fails. Use `--publish` to build only the publish binary.

The result is `publish/bin/llama`, built in the separate `publish` directory. The build defaults to FP32. The `no-ssl`, `no-xmx`, and `--aot` options also apply. `no-ssl` disables HTTPS and does not require static OpenSSL libraries.

The binary contains the llama.cpp libraries. The build copies the required Intel oneAPI runtime libraries and Level Zero loader into `publish/bin/oneapi_lib`. Copy `publish/bin` to the target machine, which still needs a compatible Intel GPU driver and system libraries. The target must have the same CPU architecture and support the instruction set selected by the build; the default x86 build requires AVX2. The script checks the binary's glibc requirement, but the copied runtime libraries must also be compatible with the target's glibc.

```sh
export LD_LIBRARY_PATH="$PWD/publish/bin/oneapi_lib:$PWD/publish/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd ./publish/bin/llama
./publish/bin/llama completion --list-devices
```

On Windows, run from a Visual Studio developer prompt with Ninja and Intel oneAPI installed:

```bat
examples\sycl\win-build-sycl.bat --publish
```

The result is `publish\bin\llama.exe`, with the Intel runtime DLLs in `publish\bin\oneapi_lib`. Add that directory to `PATH` before running the binary:

```bat
set "PATH=%CD%\publish\bin\oneapi_lib;%PATH%"
publish\bin\llama.exe completion --list-devices
```

The build defaults to FP32. The `no-ssl`, `no-xmx`, and `--aot` options are also supported. The default SSL build fetches BoringSSL; `no-ssl` disables HTTPS. Intel SYCL requires the dynamic Microsoft C++ runtime, so the target needs the Microsoft Visual C++ Redistributable, a compatible Intel GPU driver, and Windows system libraries. The llama.cpp and BoringSSL libraries are linked statically.

## Tool

|Tool Name| Function|Status|
|-|-|-|
|llama-ls-sycl-device| List all SYCL devices with ID, compute capability, max work group size, etc.|Support|

### llama-ls-sycl-device

List all SYCL devices with ID, compute capability, max work group size, etc.

1. Build the llama.cpp for SYCL for the specified target *(using GGML_SYCL_TARGET)*.

2. Enable oneAPI running environment *(if GGML_SYCL_TARGET is set to INTEL -default-)*

```
source /opt/intel/oneapi/setvars.sh
```

3. Execute

```
./build/bin/llama-ls-sycl-device
```

Check the ID in startup log, like:

```
found 2 SYCL devices:
|  |                   |                                       |       |Max    |        |Max  |Global |                     |
|  |                   |                                       |       |compute|Max work|sub  |mem    |                     |
|ID|        Device Type|                                   Name|Version|units  |group   |group|size   |       Driver version|
|--|-------------------|---------------------------------------|-------|-------|--------|-----|-------|---------------------|
| 0| [level_zero:gpu:0]|                Intel Arc A770 Graphics|    1.3|    512|    1024|   32| 16225M|            1.3.29138|
| 1| [level_zero:gpu:1]|                 Intel UHD Graphics 750|    1.3|     32|     512|   32| 62631M|            1.3.29138|

```


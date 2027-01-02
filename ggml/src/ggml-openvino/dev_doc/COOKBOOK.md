# llama.cpp OpenVINO backend cookbook

- Quick Start, supported devices, known limitations and the user environment variables: [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md).
- Internals: [developer documentation](README.md). Developer variables: [OpenVINO-ENV-VARS.md](OpenVINO-ENV-VARS.md).

## Contents

- [Conventions](#conventions)
  - [Models used](#models-used)
- [Build from source](#build-from-source)
  - [Ubuntu build script](#ubuntu-build-script)
  - [Windows build script](#windows-build-script)
- [Docker](#docker)
- [Run on each device](#run-on-each-device)
  - [Linux](#linux)
  - [Windows](#windows)
  - [llama-server](#llama-server)
  - [NPU context and prefill chunk](#npu-context-and-prefill-chunk)
  - [NPU plugin properties](#npu-plugin-properties)
  - [NPU decode hint](#npu-decode-hint)
  - [Multiple GPUs](#multiple-gpus)
- [Compiled model cache](#compiled-model-cache)
  - [CPU and GPU](#cpu-and-gpu)
  - [NPU: gemma-4 E2B example](#npu-gemma-4-e2b-example)
  - [After an update](#after-an-update)
- [Lower memory use](#lower-memory-use)
- [Part of a model on the CPU](#part-of-a-model-on-the-cpu)
- [Accuracy and quantization tuning](#accuracy-and-quantization-tuning)
  - [NPU weight precision](#npu-weight-precision)
- [NPU tuning](#npu-tuning)
- [Large MoE models](#large-moe-models)
  - [Qwen3.6-35B-A3B on the NPU](#qwen36-35b-a3b-on-the-npu)
  - [MoE models on the GPU](#moe-models-on-the-gpu)
- [Speculative decoding](#speculative-decoding)
  - [Qwen MTP on the CPU and the GPU](#qwen-mtp-on-the-cpu-and-the-gpu)
  - [DFlash, DSpark and EAGLE3 draft models](#dflash-dspark-and-eagle3-draft-models)
- [Image input](#image-input)
  - [Gemma 4 E2B on the NPU](#gemma-4-e2b-on-the-npu)
  - [Qwen3-VL 4B on the NPU](#qwen3-vl-4b-on-the-npu)
  - [Send a JPEG to the server](#send-a-jpeg-to-the-server)
- [Embeddings and perplexity](#embeddings-and-perplexity)
  - [Embeddings](#embeddings)
  - [Reranking](#reranking)
  - [Perplexity](#perplexity)
- [Profiling and debug dumps](#profiling-and-debug-dumps)
- [Op tests and CI](#op-tests-and-ci)

## Conventions

- Run the commands from the `llama.cpp` directory. The build directory is `build/ReleaseOV`, as in the [build scripts](#build-from-source).
- Models are in `~/models` on Linux and in `C:\models` on Windows. A name in `<...>` marks a file that you supply.
- `GGML_OPENVINO_DEVICE` selects the device: `CPU` (the default), `GPU` or `NPU`. See [Supported Devices](../../../../docs/backend/OPENVINO.md#supported-devices).
- The backend info lines (settings, cache hits, spill and release messages) need `-lv 4`. `llama-bench` takes `-v` instead.
- `export`, `set` and `$env:` lines stay in effect in the shell. Start each recipe in a new shell (set up OpenVINO again), or unset its variables.
- In bash, a one-run setting goes in front of the command: `GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/llama-cli ...`.

Set up OpenVINO in each new shell, before you build or run a source build. The paths are those of the build scripts.

```bash
# bash (Linux)
source /opt/intel/openvino/setupvars.sh
```

```bat
REM Command Prompt (Windows)
call "C:\Intel\openvino\setupvars.bat"
```

```powershell
# PowerShell (Windows)
& "C:\Intel\openvino\setupvars.ps1"
```

### Models used

The recipes use the GGUF files below. Download each file into `~/models`, for example:

```bash
mkdir -p ~/models
wget https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
     -O ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

| File | Hugging Face repository | Recipes |
|---|---|---|
| `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | [bartowski/Llama-3.2-1B-Instruct-GGUF][hf-llama32] | most recipes |
| `google_gemma-4-E2B-it-Q4_K_M.gguf` | [bartowski/google_gemma-4-E2B-it-GGUF][hf-gemma4] | [NPU cache](#npu-gemma-4-e2b-example), [image input](#image-input), [NPU decode hint](#npu-decode-hint) |
| `mmproj-google_gemma-4-E2B-it-f16.gguf` | [bartowski/google_gemma-4-E2B-it-GGUF][hf-gemma4] | [image input](#image-input) |
| `gemma-4-E2B-it-Q4_0.gguf`, `mmproj-F16.gguf` | [unsloth/gemma-4-E2B-it-GGUF][hf-gemma4-unsloth] | [Gemma 4 E2B on the NPU](#gemma-4-e2b-on-the-npu) |
| `Qwen3-VL-4B-Instruct-Q4_K_M.gguf`, `mmproj-F16.gguf` | [unsloth/Qwen3-VL-4B-Instruct-GGUF][hf-qwen3vl] | [image input](#image-input) |
| `Qwen_Qwen3.5-2B-Q4_K_M.gguf` | [bartowski/Qwen_Qwen3.5-2B-GGUF][hf-qwen35] | [accuracy tuning](#accuracy-and-quantization-tuning) |
| `Qwen_Qwen3.6-35B-A3B-Q4_0.gguf` | [bartowski/Qwen_Qwen3.6-35B-A3B-GGUF][hf-qwen36] | [NPU MoE](#qwen36-35b-a3b-on-the-npu), [perplexity](#perplexity) |
| `Qwen3-Embedding-0.6B-Q8_0.gguf` | [Qwen/Qwen3-Embedding-0.6B-GGUF][hf-qwen3emb] | [embeddings](#embeddings) |
| `bge-reranker-v2-m3-Q8_0.gguf` | [gpustack/bge-reranker-v2-m3-GGUF][hf-bgererank] | [reranking](#reranking) |
| `qwen3-reranker-0.6b-q8_0.gguf` | [ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF][hf-qwen3rerank] | [reranking](#reranking) |
| `Llama-3.2-1B-Instruct-Q8_0.gguf` | [bartowski/Llama-3.2-1B-Instruct-GGUF][hf-llama32] | [NPU weight precision](#npu-weight-precision) |
| `Qwen_Qwen3.5-0.8B-Q4_K_M.gguf` | [bartowski/Qwen_Qwen3.5-0.8B-GGUF][hf-qwen35-08b] | [NPU weight precision](#npu-weight-precision), [Qwen MTP](#qwen-mtp-on-the-cpu-and-the-gpu) |
| `Qwen3.6-35B-A3B-Q4_K_M.gguf` | not given: a Qwen3.5 or Qwen3.6 file with MTP weights | [Qwen MTP](#qwen-mtp-on-the-cpu-and-the-gpu) |
| `gpt-oss-20b-Q4_K_M.gguf` | [unsloth/gpt-oss-20b-GGUF][hf-gptoss] | [part of a model on the CPU](#part-of-a-model-on-the-cpu), [draft models](#dflash-dspark-and-eagle3-draft-models) |
| `EAGLE3-gpt-oss-20b.gguf` | [EntityDeletr/EAGLE3-gpt-oss-20b-GGUF][hf-gptoss-eagle3] | [draft models](#dflash-dspark-and-eagle3-draft-models) |
| `LFM3-1.7B-Q4_K_M.gguf`, `LFM3-1.7B-DSpark-Q8_0.gguf` | [LiquidAI/LFM3-1.7B-GGUF][hf-lfm3], [LiquidAI/LFM3-1.7B-DSpark-GGUF][hf-lfm3-dspark] | [draft models](#dflash-dspark-and-eagle3-draft-models) |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF][hf-muse] | [draft models](#dflash-dspark-and-eagle3-draft-models) |

[hf-llama32]: https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF
[hf-gemma4]: https://huggingface.co/bartowski/google_gemma-4-E2B-it-GGUF
[hf-gemma4-unsloth]: https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF
[hf-qwen3vl]: https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF
[hf-qwen35]: https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF
[hf-qwen35-08b]: https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF
[hf-qwen36]: https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF
[hf-lfm3]: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF
[hf-lfm3-dspark]: https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark-GGUF
[hf-muse]: https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF
[hf-qwen3emb]: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF
[hf-bgererank]: https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF
[hf-gptoss]: https://huggingface.co/unsloth/gpt-oss-20b-GGUF
[hf-gptoss-eagle3]: https://huggingface.co/EntityDeletr/EAGLE3-gpt-oss-20b-GGUF
[hf-qwen3rerank]: https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF

## Build from source

Use when: you set up a new Ubuntu or Windows machine and build llama.cpp from source.

The scripts install the build prerequisites and OpenVINO Runtime 2026.5.1. Then they build llama.cpp with the OpenVINO backend in `llama.cpp/build/ReleaseOV`.

- The scripts do not install the GPU and NPU drivers. The Ubuntu script installs only the `intel-opencl-icd` package of the distribution. See [Prerequisites](../../../../docs/backend/OPENVINO.md#prerequisites).
- The scripts pin OpenVINO 2026.5.1 in `OPENVINO_VERSION_MAJOR` and `OPENVINO_VERSION_FULL`. Edit them to use another release.
- Save a script in the directory where the `llama.cpp` directory goes. The script clones llama.cpp there if the directory is missing.
- Each run deletes `build/ReleaseOV` and builds again.

### Ubuntu build script

The script installs the build tools and the OpenCL ICD with `sudo apt-get`. It downloads OpenVINO Runtime to `/opt/intel/openvino_2026.5.1` and points the symlink `/opt/intel/openvino` at it. Then it builds llama.cpp with Ninja. Save it as `build-llamacpp-ov.sh`, then run it:

```bash
chmod +x build-llamacpp-ov.sh
./build-llamacpp-ov.sh
```

<details>
<summary>Full build script for Ubuntu (<code>build-llamacpp-ov.sh</code>, 107 lines)</summary>

```bash
#!/usr/bin/env bash
# ============================================
# llama.cpp OpenVINO Build Script (Ninja)
# ============================================
set -euo pipefail

OPENVINO_VERSION_MAJOR="2026.5.1"
OPENVINO_VERSION_FULL="2026.5.1.23908.ab249a03430"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENVINO_INSTALL_DIR="/opt/intel/openvino_${OPENVINO_VERSION_MAJOR}"
OPENVINO_LINK_DIR="/opt/intel/openvino"
OPENVINO_TGZ="${SCRIPT_DIR}/openvino.tgz"
UBUNTU_MAJOR="$(. /etc/os-release && echo "${VERSION_ID%%.*}")"  # 22, 24 or 26
OPENVINO_URL="https://storage.openvinotoolkit.org/repositories/openvino/packages/${OPENVINO_VERSION_MAJOR}/linux/openvino_toolkit_ubuntu${UBUNTU_MAJOR}_${OPENVINO_VERSION_FULL}_x86_64.tgz"

case "${UBUNTU_MAJOR}" in
    22|24|26) ;;
    *) echo "Unsupported Ubuntu version ${UBUNTU_MAJOR}: OpenVINO archives exist for Ubuntu 22, 24 and 26." >&2; exit 1 ;;
esac

echo "============================================"
echo "Installing prerequisites (apt)..."
echo "============================================"
sudo apt-get update
sudo apt-get install -y \
    build-essential libssl-dev libtbb12 \
    cmake ninja-build python3-pip \
    curl wget tar git

echo "============================================"
echo "Installing OpenCL runtime + headers..."
echo "============================================"
sudo apt-get install -y \
    ocl-icd-opencl-dev opencl-headers opencl-clhpp-headers intel-opencl-icd

cd "${SCRIPT_DIR}"

# ============================================
# Clone llama.cpp if missing
# ============================================
if [[ ! -f "llama.cpp/CMakeLists.txt" ]]; then
    echo "Cloning llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp
fi

# ============================================
# Setup OpenVINO: download & extract to /opt/intel/openvino_${OPENVINO_VERSION_MAJOR}, then point
# /opt/intel/openvino at it via symlink so the active version is swappable.
# ============================================
if [[ -f "${OPENVINO_INSTALL_DIR}/setupvars.sh" ]]; then
    echo "OpenVINO ${OPENVINO_VERSION_MAJOR} already installed at ${OPENVINO_INSTALL_DIR}. Skipping download."
else
    echo "OpenVINO not found at ${OPENVINO_INSTALL_DIR}. Starting download..."
    curl -fL -o "${OPENVINO_TGZ}" "${OPENVINO_URL}"

    echo "Extracting OpenVINO to ${OPENVINO_INSTALL_DIR}..."
    sudo mkdir -p "${OPENVINO_INSTALL_DIR}"
    sudo tar -xzf "${OPENVINO_TGZ}" -C "${OPENVINO_INSTALL_DIR}" --strip-components=1
    rm -f "${OPENVINO_TGZ}"
fi

# Refresh symlink: /opt/intel/openvino -> /opt/intel/openvino_${OPENVINO_VERSION_MAJOR}
sudo ln -sfn "${OPENVINO_INSTALL_DIR}" "${OPENVINO_LINK_DIR}"

OPENVINO_ROOT="${OPENVINO_LINK_DIR}"
echo "OpenVINO Ready: ${OPENVINO_ROOT} -> ${OPENVINO_INSTALL_DIR}"

# Install OpenVINO's own runtime dependencies (one-time per system).
if [[ -x "${OPENVINO_ROOT}/install_dependencies/install_openvino_dependencies.sh" ]]; then
    echo "============================================"
    echo "Installing OpenVINO runtime dependencies..."
    echo "============================================"
    echo "Y" | sudo -E "${OPENVINO_ROOT}/install_dependencies/install_openvino_dependencies.sh"
fi

# ============================================
# Clean old build cache
# ============================================
cd "${SCRIPT_DIR}/llama.cpp"
if [[ -d "build/ReleaseOV" ]]; then
    echo "Removing old build directory..."
    rm -rf "build/ReleaseOV"
fi

echo "============================================"
echo "Configuring with CMake..."
echo "============================================"
set +u
source "${OPENVINO_ROOT}/setupvars.sh"
set -u

cmake -B build/ReleaseOV -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENVINO=ON

cmake --build build/ReleaseOV --parallel

echo "============================================"
echo "Build completed successfully!"
echo "============================================"
echo "Binaries: $(pwd)/build/ReleaseOV/bin"
echo
echo "NOTE: To run, source setupvars.sh and pick a device:"
echo "  source /opt/intel/openvino/setupvars.sh"
echo "  export GGML_OPENVINO_DEVICE=CPU   # or GPU / NPU"
echo "  ./build/ReleaseOV/bin/llama-cli -m model.gguf"
```

</details>

Verify: the script prints `Build completed successfully!`. Then list the devices that the build sees:

```bash
cd llama.cpp
source /opt/intel/openvino/setupvars.sh
./build/ReleaseOV/bin/llama-cli --list-devices
```

### Windows build script

The script installs Git, Ninja, CMake, Visual Studio 2022 Build Tools and OpenCL (with vcpkg in `C:\vcpkg`). It downloads OpenVINO Runtime to `C:\Intel\openvino_2026.5.1` and points the junction `C:\Intel\openvino` at it. Then it builds llama.cpp with Ninja. Save it as `build-llamacpp-ov.bat`, then run it from Command Prompt or PowerShell:

```bat
REM Command Prompt
build-llamacpp-ov.bat
```

```powershell
# PowerShell
.\build-llamacpp-ov.bat
```

<details>
<summary>Full build script for Windows (<code>build-llamacpp-ov.bat</code>, 199 lines)</summary>

```bat
@echo off
setlocal enabledelayedexpansion

REM ============================================
REM llama.cpp OpenVINO Build Script (Ninja)
REM ============================================

set "OPENVINO_VERSION_MAJOR=2026.5.1"
set "OPENVINO_VERSION_FULL=2026.5.1.23908.ab249a03430"

set "SCRIPT_DIR=%~dp0"
set "VCPKG_DIR=C:\vcpkg"
set "OPENVINO_INSTALL_DIR=C:\Intel\openvino_%OPENVINO_VERSION_MAJOR%"
set "OPENVINO_LINK_DIR=C:\Intel\openvino"
set "OPENVINO_ZIP=%SCRIPT_DIR%openvino.zip"
set "OPENVINO_EXTRACT_TMP=%SCRIPT_DIR%openvino_extract_tmp"
set "OPENVINO_URL=https://storage.openvinotoolkit.org/repositories/openvino/packages/%OPENVINO_VERSION_MAJOR%/windows/openvino_toolkit_windows_%OPENVINO_VERSION_FULL%_x86_64.zip"

echo ============================================
echo Installing prerequisites...
echo ============================================
winget install --id Git.Git -e --accept-source-agreements --accept-package-agreements 2>nul
REM winget refuses Ninja in an elevated window. Visual Studio Build Tools include Ninja, so the build still works.
winget install --id Ninja-build.Ninja -e --accept-source-agreements --accept-package-agreements 2>nul
winget install --id Kitware.CMake -e --accept-source-agreements --accept-package-agreements 2>nul

REM Ensure Visual Studio Build Tools are installed.
echo Checking for Visual Studio Build Tools...
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS_INSTALLED="
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2^>nul`) do (
        set "VS_INSTALLED=%%i"
    )
)
if defined VS_INSTALLED (
    echo Visual Studio with VC++ x86/x64 tools already present at "!VS_INSTALLED!". Skipping winget install.
) else (
    winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended" --accept-source-agreements --accept-package-agreements
    if errorlevel 1 (
        echo WARNING: winget could not install Visual Studio Build Tools automatically.
        echo Install manually from https://aka.ms/vs/17/release/vs_BuildTools.exe ^(select the "Desktop development with C++" workload^)
        echo and re-run this script from a "Developer Command Prompt for VS 2022".
    )
)

REM winget changes PATH for new windows only. If a tool is missing in this window, add the saved PATH.
set "TOOL_MISSING="
for %%t in (git ninja cmake) do (
    where %%t >nul 2>nul || set "TOOL_MISSING=1"
)
if defined TOOL_MISSING (
    for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=!PATH!;%%i"
)
where git >nul 2>nul
if errorlevel 1 (
    echo ERROR: Git was not found. Install it from https://git-scm.com, then run this script again in a new window.
    exit /b 1
)

echo ============================================
echo Installing OpenCL via vcpkg...
echo ============================================
if not exist "%VCPKG_DIR%" (
    git clone https://github.com/microsoft/vcpkg "%VCPKG_DIR%"
    cd /d "%VCPKG_DIR%"
    call bootstrap-vcpkg.bat
    call vcpkg integrate install
)
cd /d "%VCPKG_DIR%"
call vcpkg install opencl

cd /d "%SCRIPT_DIR%"

REM ============================================
REM Clone llama.cpp if missing
REM ============================================
if not exist "llama.cpp\CMakeLists.txt" (
    echo Cloning llama.cpp...
    git clone https://github.com/ggml-org/llama.cpp
)

cd /d "llama.cpp"
set "SCRIPT_DIR=%CD%"

REM ============================================
REM Setup OpenVINO: download & extract to C:\Intel\openvino_%OPENVINO_VERSION_MAJOR%, then point
REM C:\Intel\openvino at it via a directory junction (mklink /J).
REM ============================================

if exist "%OPENVINO_INSTALL_DIR%\setupvars.bat" (
    echo OpenVINO %OPENVINO_VERSION_MAJOR% already installed at "%OPENVINO_INSTALL_DIR%". Skipping download.
) else (
    echo OpenVINO not found at "%OPENVINO_INSTALL_DIR%". Starting download...

    curl -fL -o "%OPENVINO_ZIP%" "%OPENVINO_URL%"
    if errorlevel 1 (
        echo ERROR: Download failed.
        exit /b 1
    )

    echo Extracting OpenVINO...
    if exist "%OPENVINO_EXTRACT_TMP%" rmdir /s /q "%OPENVINO_EXTRACT_TMP%"
    mkdir "%OPENVINO_EXTRACT_TMP%"
    tar -xf "%OPENVINO_ZIP%" -C "%OPENVINO_EXTRACT_TMP%"
    if errorlevel 1 (
        echo ERROR: Extraction failed.
        exit /b 1
    )

    REM Move the single top-level folder contents into the versioned install dir.
    set "OPENVINO_EXTRACTED="
    for /d %%i in ("%OPENVINO_EXTRACT_TMP%\*") do set "OPENVINO_EXTRACTED=%%i"
    if not defined OPENVINO_EXTRACTED (
        echo ERROR: Could not locate extracted OpenVINO folder under "%OPENVINO_EXTRACT_TMP%".
        exit /b 1
    )
    if not exist "%OPENVINO_INSTALL_DIR%" mkdir "%OPENVINO_INSTALL_DIR%"
    xcopy /e /i /y /q "!OPENVINO_EXTRACTED!\*" "%OPENVINO_INSTALL_DIR%\" >nul
    if errorlevel 1 (
        echo ERROR: Failed to copy OpenVINO from "!OPENVINO_EXTRACTED!" to "%OPENVINO_INSTALL_DIR%".
        echo Re-run this script from an elevated Command Prompt ^(Run as administrator^) if access is denied.
        exit /b 1
    )

    rmdir /s /q "%OPENVINO_EXTRACT_TMP%"
    del "%OPENVINO_ZIP%"
)

REM Refresh junction: C:\Intel\openvino -> C:\Intel\openvino_<version>.
REM `mklink /J` creates a directory junction (no admin / Developer Mode required).
if exist "%OPENVINO_LINK_DIR%" rmdir "%OPENVINO_LINK_DIR%"
mklink /J "%OPENVINO_LINK_DIR%" "%OPENVINO_INSTALL_DIR%" >nul
if errorlevel 1 (
    echo ERROR: Failed to create junction "%OPENVINO_LINK_DIR%" -^> "%OPENVINO_INSTALL_DIR%".
    echo If "%OPENVINO_LINK_DIR%" already exists as a regular non-empty folder, remove it manually and re-run.
    exit /b 1
)

set "OPENVINO_ROOT=%OPENVINO_LINK_DIR%"
echo OpenVINO Ready: %OPENVINO_ROOT% -^> %OPENVINO_INSTALL_DIR%


echo ============================================
echo Setting up compiler environment...
echo ============================================
REM Locate Visual Studio Build Tools vcvars64.bat
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VS_PATH=%%i"
    )
)
if defined VS_PATH (
    call "%VS_PATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
) else (
    echo WARNING: Visual Studio Build Tools not found. Compiler may be missing.
)

REM ============================================
REM Clean old build cache
REM ============================================
if exist "build\ReleaseOV" (
    echo Removing old build directory ...
    rmdir /s /q "build\ReleaseOV"
)

echo ============================================
echo Configuring with CMake...
echo ============================================
call "%OPENVINO_ROOT%\setupvars.bat" >nul 2>nul

cmake -B build\ReleaseOV -G Ninja ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DGGML_OPENVINO=ON ^
    -DCMAKE_TOOLCHAIN_FILE="%VCPKG_DIR%\scripts\buildsystems\vcpkg.cmake"

if errorlevel 1 (
    echo If you continue to face CMAKE errors, make sure to install:
    echo   winget install Microsoft.VisualStudio.2022.BuildTools
    echo   Then run the "Developer Command Prompt for VS 2022" and launch this script from there.
    exit /b 1
)

cmake --build build\ReleaseOV --config Release
if errorlevel 1 exit /b 1

echo ============================================
echo Build completed successfully^^!
echo ============================================
echo Binaries: %CD%\build\ReleaseOV\bin
echo.
echo NOTE: To run, source setupvars.bat and pick a device:
echo   call "C:\Intel\openvino\setupvars.bat"
echo   set GGML_OPENVINO_DEVICE=CPU^&^& REM or GPU / NPU
echo   build\ReleaseOV\bin\llama-cli.exe -m model.gguf
echo.

endlocal
```

</details>

- If winget cannot register Visual Studio Build Tools on the first run, install them once by hand. Then run the script again from an elevated **Developer Command Prompt for VS 2022**.

Verify: the script prints `Build completed successfully!`. Then list the devices that the build sees:

```bat
cd llama.cpp
call "C:\Intel\openvino\setupvars.bat"
build\ReleaseOV\bin\llama-cli.exe --list-devices
```

## Docker

Use when: you want to run the OpenVINO backend without a local build.

The images come from [.devops/openvino.Dockerfile](../../../../.devops/openvino.Dockerfile).

- The images contain OpenVINO Runtime and the user-space GPU and NPU drivers.
- The host needs only the GPU or NPU kernel driver and the device nodes: `/dev/dri` for the GPU, `/dev/accel` for the NPU.

Prebuilt images for `linux/amd64` are on the GitHub Container Registry:

```bash
# full: all binaries and the Python tools
# light: llama, llama-cli and llama-completion
# server: llama and llama-server
docker pull ghcr.io/ggml-org/llama.cpp:full-openvino
docker pull ghcr.io/ggml-org/llama.cpp:light-openvino
docker pull ghcr.io/ggml-org/llama.cpp:server-openvino
```

Build the images locally:

```bash
# base: the shared libraries, OpenVINO Runtime and the GPU and NPU drivers; no entrypoint
docker build --target=base -t llama-openvino:base -f .devops/openvino.Dockerfile .

# full: all binaries, the Python conversion scripts and gguf-py; entrypoint /app/tools.sh
docker build --target=full -t llama-openvino:full -f .devops/openvino.Dockerfile .

# light: llama, llama-cli and llama-completion; entrypoint llama-cli
docker build --target=light -t llama-openvino:light -f .devops/openvino.Dockerfile .

# server: llama and llama-server; entrypoint llama-server, with a health check on /health
docker build --target=server -t llama-openvino:server -f .devops/openvino.Dockerfile .
```

Behind a proxy, pass the proxy to the build:

```bash
docker build --build-arg http_proxy=$http_proxy --build-arg https_proxy=$https_proxy \
    --target=server -t llama-openvino:server -f .devops/openvino.Dockerfile .
```

Verify: the light image runs `llama-cli`, so the arguments go to `llama-cli`. `--list-devices` prints the OpenVINO devices that the container sees.

```bash
# CPU only
docker run --rm llama-openvino:light --list-devices

# With GPU access: the list also shows GGML_OPENVINO_DEVICE=GPU
docker run --rm --device=/dev/dri --group-add=$(stat -c "%g" /dev/dri/render* | head -n 1) \
    llama-openvino:light --list-devices

# With NPU access: the list also shows GGML_OPENVINO_DEVICE=NPU
docker run --rm --device=/dev/accel --group-add=$(stat -c "%g" /dev/accel/accel* | head -n 1) \
    llama-openvino:light --list-devices
```

Run `llama-cli` in a container. The examples mount the models in `~/models`. For a prebuilt image, use `ghcr.io/ggml-org/llama.cpp:light-openvino` instead of `llama-openvino:light`.

CPU:

```bash
docker run --rm -it -v ~/models:/models \
    llama-openvino:light --no-warmup -c 1024 -m /models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

GPU (integrated or discrete):

```bash
docker run --rm -it -v ~/models:/models \
    --device=/dev/dri --group-add=$(stat -c "%g" /dev/dri/render* | head -n 1) -u $(id -u):$(id -g) \
    --env=GGML_OPENVINO_DEVICE=GPU \
    llama-openvino:light --no-warmup -c 1024 -m /models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

NPU:

```bash
docker run --rm -it -v ~/models:/models \
    --device=/dev/accel --group-add=$(stat -c "%g" /dev/accel/accel* | head -n 1) -u $(id -u):$(id -g) \
    --env=GGML_OPENVINO_DEVICE=NPU \
    llama-openvino:light --no-warmup -c 512 -m /models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

Run llama-server in a container with the `llama-openvino:server` image (prebuilt: `ghcr.io/ggml-org/llama.cpp:server-openvino`). The server listens on `0.0.0.0:8080`. Test it with the curl commands in [llama-server](#llama-server).

```bash
# CPU: drop --device, --group-add, -u and --env. NPU: use the NPU options of the llama-cli example, and -c 512.
docker run --rm -it -v ~/models:/models -p 8080:8080 \
    --device=/dev/dri --group-add=$(stat -c "%g" /dev/dri/render* | head -n 1) -u $(id -u):$(id -g) \
    --env=GGML_OPENVINO_DEVICE=GPU \
    llama-openvino:server --no-warmup -c 1024 -m /models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

## Run on each device

Set up OpenVINO in the shell first: [Conventions](#conventions).

### Linux

GPU (CPU is the default when `GGML_OPENVINO_DEVICE` is unset):

```bash
export GGML_OPENVINO_DEVICE=GPU
# Check the device
./build/ReleaseOV/bin/llama-cli --list-devices
# llama-simple: generate 50 tokens, then exit
./build/ReleaseOV/bin/llama-simple -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -n 50 "The story of AI is "
# llama-bench
./build/ReleaseOV/bin/llama-bench -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
# Chat mode (type /exit to quit)
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

NPU:

```bash
export GGML_OPENVINO_DEVICE=NPU
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512
```

### Windows

Download a model. The commands run in Command Prompt and in PowerShell. In Windows PowerShell, `curl` is an alias of `Invoke-WebRequest`, so the command calls `curl.exe`.

```bat
mkdir C:\models
curl.exe -L https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf -o C:\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

Select the device. In Command Prompt:

```bat
REM GPU, or NPU
set GGML_OPENVINO_DEVICE=GPU
```

In PowerShell:

```powershell
# GPU, or NPU
$env:GGML_OPENVINO_DEVICE = "GPU"
```

Run the model. The commands run in Command Prompt and in PowerShell. On the NPU, use `-c 512` with `llama-cli`.

```bat
build\ReleaseOV\bin\llama-simple.exe -m "C:\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf" -n 50 "The story of AI is "
build\ReleaseOV\bin\llama-bench.exe -m "C:\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
build\ReleaseOV\bin\llama-cli.exe -m "C:\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf" -c 1024
```

- `llama-simple` generates 50 tokens, then exits.
- `llama-cli` starts chat mode. Type `/exit` to quit.

### llama-server

```bash
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-server -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --port 8080 -c 1024
```

Verify:

- Option 1: open http://localhost:8080 in a browser for Llama Chat, the built-in chat app of llama-server.
- Option 2: test the server with curl, from a new terminal:

```bash
# Behind a proxy, keep localhost off the proxy
export NO_PROXY=localhost,127.0.0.1

# Health endpoint
curl -f http://localhost:8080/health

# A simple prompt
curl -X POST "http://localhost:8080/v1/chat/completions" -H "Content-Type: application/json" \
 -d '{"messages":[{"role":"user","content":"Write a poem about OpenVINO"}],"max_tokens":100}' | jq .
```

NPU with several slots:

```bash
# NPU: several slots need the unified KV cache (--kv-unified).
# Without -np, llama-server uses 4 slots with the unified KV cache.
export GGML_OPENVINO_DEVICE=NPU
./build/ReleaseOV/bin/llama-server -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --port 8080 -c 1024 -np 2 --kv-unified
```

### NPU context and prefill chunk

Use when: a model on the NPU runs out of memory, fails or runs slowly, or long prompts are slow.

Set the context size. Why: the context limitation in [NPU](../../../../docs/backend/OPENVINO.md#npu).

```bash
export GGML_OPENVINO_DEVICE=NPU
# The smallest context that fits the use: -c 512, or -c 256 for larger models
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512
```

Verify: `-lv 4` shows the context in use on the `llama_context: n_ctx` line.

```bash
GGML_OPENVINO_DEVICE=NPU ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 8 -no-cnv -p "Hello" -lv 4 2>&1 | grep "llama_context: n_ctx "
```

Set the prefill chunk size:

```bash
export GGML_OPENVINO_DEVICE=NPU
# Tokens in one NPU prefill step (default 256, or 512 for a model with GATED_DELTA_NET such as Qwen3.5).
# A larger value can make long prompts faster. It also makes the first load longer.
export GGML_OPENVINO_PREFILL_CHUNK_SIZE=512
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

### NPU plugin properties

Use when: you select the NPU compiler, set the number of compiler threads, or want more NPU plugin logs.

```bash
export GGML_OPENVINO_DEVICE=NPU
# NPU_COMPILER_TYPE=PLUGIN: the compiler in OpenVINO instead of the one in the NPU driver
# COMPILATION_NUM_THREADS=1: one compiler thread. On the tested dense models, the RAM peak stays the same.
# LOG_LEVEL=LOG_INFO: more NPU plugin logs
export GGML_OPENVINO_NPU_CONFIG="NPU_COMPILER_TYPE=PLUGIN,COMPILATION_NUM_THREADS=1,LOG_LEVEL=LOG_INFO"
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512 -lv 4
```

Verify:

- With `-lv 4`, the log shows one `GGML OpenVINO: NPU config override KEY=VALUE` line for each property.
- `LOG_LEVEL=LOG_INFO` adds the info lines of the NPU plugin.
- If OpenVINO rejects a property, the load fails, and the error names the variable.

Notes:

- The format and the property values: [Plugin properties](../../../../docs/backend/OPENVINO.md#plugin-properties). The properties that the backend sets: [NPU plugin properties](OpenVINO-ENV-VARS.md#npu-plugin-properties).

### NPU decode hint

Use when: decode on the NPU is too slow, and a longer first load is acceptable.

```bash
export GGML_OPENVINO_DEVICE=NPU
# BEST_PERF: compile the decode graph as one NPUW subgraph (NPUW_ONLINE_PIPELINE=NONE)
# The prefill graph does not change.
export GGML_OPENVINO_NPU_CONFIG="NPUW_LLM_GENERATE_HINT=BEST_PERF"
./build/ReleaseOV/bin/llama-cli -m ~/models/google_gemma-4-E2B-it-Q4_K_M.gguf -c 512 -lv 4
```

Verify: with `-lv 4`, the log shows `GGML OpenVINO: NPU config override NPUW_LLM_GENERATE_HINT=BEST_PERF`.

Compare the decode speed without and with the hint. The `eval time` line gives the decode speed in tokens per second.

```bash
export GGML_OPENVINO_DEVICE=NPU
M=~/models/google_gemma-4-E2B-it-Q4_K_M.gguf
env -u GGML_OPENVINO_NPU_CONFIG ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -n 64 --ignore-eos -no-cnv -p "Hello" -lv 4 2>&1 | grep -E "print: +eval time"
GGML_OPENVINO_NPU_CONFIG="NPUW_LLM_GENERATE_HINT=BEST_PERF" ./build/ReleaseOV/bin/llama-completion -m $M -c 512 -n 64 --ignore-eos -no-cnv -p "Hello" -lv 4 2>&1 | grep -E "print: +eval time"
```

Notes:

- How the backend handles the hint, and which properties win: [NPU plugin properties](OpenVINO-ENV-VARS.md#npu-plugin-properties).
- The first compilation takes longer with the hint. The difference grows with `-c`, because the backend compiles one decode graph for each KV window. To compile only once, use the [compiled model cache](#compiled-model-cache).
- The hint can raise the RAM peak a little. On the tested models, the accuracy against the ggml CPU reference does not get worse. The decode speed gain depends on the model and on `-c`.

### Multiple GPUs

```bash
# List the devices
./build/ReleaseOV/bin/llama-cli --list-devices
```

```bash
# With several GPUs, select one by name. GPU alone is not available then.
export GGML_OPENVINO_DEVICE=GPU.1
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

```bash
# Split a model across two GPUs by layer
export GGML_OPENVINO_DEVICE=GPU.0,GPU.1
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024 -sm layer
```

- What `--list-devices` shows: [Supported Devices](../../../../docs/backend/OPENVINO.md#supported-devices). Multi-GPU limitations: [GPU](../../../../docs/backend/OPENVINO.md#gpu).

## Compiled model cache

The cache keeps compiled models on disk, so later starts of the same model load faster.

- One directory can hold the cached models of different models and settings.
- Use the same model and the same settings in every run: see [Compiled model cache](../../../../docs/backend/OPENVINO.md#compiled-model-cache). Cache-only mode: [CPU and GPU](#cpu-and-gpu). How the backend builds the key: [Cache key](README.md#cache-key).

### CPU and GPU

Use when: you start the same model on the CPU or the GPU again and again.

First run: compile the model and write the cache.

```bash
# -lv 4 logs "model cache WROTE". Wait for it, and for the workload to complete, before you stop the run.
# An interrupted export is not cached.
export GGML_OPENVINO_DEVICE=GPU   # or CPU
export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=$HOME/ov_cache
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024 -lv 4
```

Later runs (optional): cache-only mode. It requires the cached model and skips the weight upload and the compilation.

```bash
# Use the same device, model and settings as in the first run
export GGML_OPENVINO_DEVICE=GPU   # or CPU
export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=$HOME/ov_cache
export GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024 -lv 4
```

Verify: with `-lv 4`, the log shows `model cache HIT`. In cache-only mode, a missing or incompatible graph stops the run with an error. It does not compile the graph without weights.

Cache-only mode requirements:

- `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` is set.
- Linux or Windows.
- mmap loading: `--load-mode mmap`, or the default (`auto`) when all selected devices support mmap. Cache-only mode stops with an error with `-lm none`.
- A model that runs fully on OpenVINO, with dynamic CPU or GPU graphs. CPU fallback is not supported. Layers or experts that you keep on the CPU are allowed: [Part of a model on the CPU](#part-of-a-model-on-the-cpu). Static graphs (the NPU, or `GGML_OPENVINO_FORCE_STATIC=1`), `GGML_OPENVINO_DISABLE_CACHE=1` and `GGML_OPENVINO_ENABLE_FALLBACK=1` stop the backend with an error.
- Do not use tensor validation or mlock when you want to avoid weight reads.

Settings between the first run and cache-only runs:

- Keep every `GGML_OPENVINO_*` variable as in the first run, set or unset, except the four below. Many variables are part of the cache key: a different value selects another cache entry, and cache-only mode then fails. Which variables are in the key: [Cache key](README.md#cache-key).
- These four can differ:
  - `GGML_OPENVINO_COMPILE_MEM_SPILL` and `GGML_OPENVINO_COMPILE_MEM_SPILL_DIR`: optional in the first run, ignored in cache-only mode.
  - `GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS`: changes output bindings and selects host staging for compact recurrent rows.
  - `GGML_OPENVINO_KV_SLICE`: a runtime binding option. The same dynamic compiled graph accepts both KV tensor sizes. See [KV cache binding](README.md#kv-cache-binding).

Notes:

- Cache-only mode uses the settings of the current process. A different workload can need another graph. Run that workload once without cache-only mode first.
- MoE models are not written to the cache on CPU, so cache-only mode does not work for them on CPU. GPU MoE and CPU dense graph imports were tested.
- A cache hit without cache-only mode shortens the load. It uses about as much RAM as a run without the cache.
- Cache-only mode skips the weight reads of the backend only. The llama.cpp loader still reads the GGUF metadata, the tokenizer data and the tensor descriptors, and the graph is still built. Depending on its prefetch settings, the loader can read weight pages: `MAP_POPULATE` or read-ahead on Linux, `PrefetchVirtualMemory` on Windows. Loading without mmap reads all the weights.
- Windows: cache-only mode commits virtual memory for the backend buffers without touching the weight pages. Large models can still reach the system commit limit. The model-buffer size in the loader log is this virtual size.
- The cache entries are tied to the GGUF file. Replacing, copying or modifying the file invalidates them. Keep the file unchanged while the model loads and runs.
- Use the same device and the same OpenVINO version. After an update of llama.cpp or OpenVINO, see [After an update](#after-an-update).
- On CPU and GPU, each cached model holds its weights, so it can approach the model size on disk. Loading a cached model still reads its file and initializes the device.

### NPU: gemma-4 E2B example

Use when: you start the same model on the NPU again and again. Only the first start compiles the model.

On the NPU, the cache holds the compiled models without weights, plus one shared weights file.

1. Run once to compile and save the model:

   ```bash
   # This start takes longer: the backend compiles the model for the NPU
   # and saves it in the cache directory.
   # A message says "no usable cached model ... compiling it".
   # Use the model as usual, then exit with /exit.
   export GGML_OPENVINO_DEVICE=NPU
   export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=$HOME/ov_cache
   # Optional: slightly less memory; may lower accuracy
   export GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT=q4_0_128
   # Optional: can make long prompts faster; makes the first run longer
   export GGML_OPENVINO_PREFILL_CHUNK_SIZE=512
   ./build/ReleaseOV/bin/llama-cli -m ~/models/google_gemma-4-E2B-it-Q4_K_M.gguf -c 4096
   ```

2. On every later start, load the model from the cache:

   ```bash
   # The backend loads the compiled model instead of compiling it.
   # With -lv 4, the log shows "model cache HIT".
   # An update of llama.cpp or OpenVINO, a changed setting or a changed -c value compiles and saves again,
   # or stops with an error when GGML_OPENVINO_SELF_CONTAINED_MMAP=1 is set.
   export GGML_OPENVINO_DEVICE=NPU
   export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=$HOME/ov_cache
   export GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT=q4_0_128
   export GGML_OPENVINO_PREFILL_CHUNK_SIZE=512
   # Optional, later runs only: use the memory-mapped GGUF file as the model buffer.
   # It fails without the cache of step 1.
   export GGML_OPENVINO_SELF_CONTAINED_MMAP=1
   ./build/ReleaseOV/bin/llama-cli -m ~/models/google_gemma-4-E2B-it-Q4_K_M.gguf -c 4096 -lv 4
   ```

- With the default settings, the first prompt writes the prefill model of every KV window up to `-c`. Later runs with the same `-c` find a cached model for any prompt length.

### After an update

Use when: you installed a new version of llama.cpp with changed backend code, or a new version of OpenVINO. The new version does not use the old cache.

```bash
export GGML_OPENVINO_DEVICE=NPU   # or CPU, GPU
export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=$HOME/ov_cache

# Recommended: delete the old cache to free disk space.
# If you do not delete it, the new version creates its cache in a new subfolder, and the old files stay on the disk.
rm -r $HOME/ov_cache

# First start after the update: creates the cache again (slow).
# These two settings only read the cache, so do not set them in this run.
unset GGML_OPENVINO_SELF_CONTAINED_MMAP GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024

# Later starts: use the cache (fast)
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
# Optional, NPU only: less RAM
GGML_OPENVINO_SELF_CONTAINED_MMAP=1 ./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

- An update that changes neither the backend nor OpenVINO keeps the cache. If you are not sure, start the model first. When the cache is not valid any more, a message names the new subfolder: then delete the other cache files in the directory.
- Developers: each build with changed backend sources creates a new subfolder. Delete the directory from time to time.

## Lower memory use

Use when: the RAM peak is too high while a model loads and compiles.

While a model compiles, the GPU and CPU plugins keep their own copy of the weights. The backend keeps its copy too. On integrated GPUs, both copies are in RAM. The NPU plugin also keeps its own copy, and on the NPU both copies stay in RAM while the model runs. The settings below lower the RAM in use. They do not change the output, except `GGML_OPENVINO_GPU_HOST_GET_ROWS`, which `GGML_OPENVINO_MEMORY_OPTIMIZE=1` sets on the GPU.

Pick the setting for your case:

| Case | Setting |
|---|---|
| GPU or CPU, large model, Linux: the lowest peak, also when RAM is free | `GGML_OPENVINO_COMPILE_MEM_SPILL=0.1` |
| GPU or CPU: spill only when RAM runs out | `GGML_OPENVINO_COMPILE_MEM_SPILL=1` |
| GPU | nothing: `GGML_OPENVINO_RELEASE_WEIGHTS=1` is the default |
| NPU, without the compiled model cache | `GGML_OPENVINO_RELEASE_WEIGHTS=1` |
| CPU, MoE model | `GGML_OPENVINO_REDUCE_COMPILE_MEM=1` |
| GPU, a model that does not fit in the free GPU memory | keep some weights on the CPU: [Part of a model on the CPU](#part-of-a-model-on-the-cpu) |
| All of the above at once | `GGML_OPENVINO_MEMORY_OPTIMIZE=1` |
| CPU or GPU, the same model started again and again | cache-only mode: [CPU and GPU](#cpu-and-gpu) |
| NPU, later runs from the compiled model cache | `GGML_OPENVINO_SELF_CONTAINED_MMAP=1`: [NPU: gemma-4 E2B example](#npu-gemma-4-e2b-example) |

Spill with a cap (GPU or CPU, Linux):

```bash
export GGML_OPENVINO_DEVICE=GPU   # or CPU
# Keep at most 10% of the weights in RAM while the model loads and compiles.
# This lowers the peak the most, also when RAM is free. The first token can come later.
export GGML_OPENVINO_COMPILE_MEM_SPILL=0.1
# Optional: another spill directory (default /var/tmp), on a local disk, not tmpfs
export GGML_OPENVINO_COMPILE_MEM_SPILL_DIR=$HOME/ov_spill
mkdir -p $GGML_OPENVINO_COMPILE_MEM_SPILL_DIR
./build/ReleaseOV/bin/llama-cli -m ~/models/<large-model>.gguf -c 1024 -lv 4
```

Release the NPU weights:

```bash
export GGML_OPENVINO_DEVICE=NPU
# Release the host copy of the weights after each NPU compile
export GGML_OPENVINO_RELEASE_WEIGHTS=1
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024 -lv 4
```

All at once. What `GGML_OPENVINO_MEMORY_OPTIMIZE=1` sets on each device: [Memory optimization](OpenVINO-ENV-VARS.md#memory-optimization).

```bash
export GGML_OPENVINO_DEVICE=GPU   # or CPU, NPU
export GGML_OPENVINO_MEMORY_OPTIMIZE=1
./build/ReleaseOV/bin/llama-cli -m ~/models/<large-model>.gguf -c 1024
```

Verify, with `-lv 4`:

- Spill: the log shows `buffer spilled to <directory> (<N> MB, file-backed)`. With a fraction, it also shows `at most <N> of <M> MB of the spilled weights stay in RAM`.
- Too little disk space or a tmpfs directory gives a warning, and the backend uses RAM.
- Release (GPU by default, NPU with `GGML_OPENVINO_RELEASE_WEIGHTS=1`): the log shows `released <N> MB of host weight buffers`. A later write from the model file shows `wrote <N> MB of host weights again from the model file in <T> s`.

Notes:

- `-lm none` (no mmap) does not lower the RAM in use.
- The variables, and the disk space, load time and tmpfs details of the spill: [Memory optimization](OpenVINO-ENV-VARS.md#memory-optimization).

## Part of a model on the CPU

Use when: a model does not fit in the free GPU memory, or you want to keep GPU memory free. The ggml CPU backend runs the part on the CPU. OpenVINO runs the rest on the GPU.

| Case | Option |
|---|---|
| Automatic split | nothing: `--fit` is on by default. `--fit-target <MiB>` sets how much GPU memory stays free. |
| MoE model, a little too large | `--n-cpu-moe <N>`: the experts of the first N layers on the CPU |
| MoE model, the lowest GPU memory with the attention on the GPU | `--cpu-moe`: all experts on the CPU |
| Dense model | `-ngl <N>`: only N layers on the GPU |

```bash
export GGML_OPENVINO_DEVICE=GPU
# Automatic split: keep 4096 MiB of the GPU memory free (default 1024)
./build/ReleaseOV/bin/llama-cli -m ~/models/<large-model>.gguf -c 4096 --fit-target 4096
```

```bash
export GGML_OPENVINO_DEVICE=GPU
# MoE model: the experts of the first 12 layers on the CPU. Raise N until the model fits.
./build/ReleaseOV/bin/llama-server -m ~/models/gpt-oss-20b-Q4_K_M.gguf -c 4096 --n-cpu-moe 12
```

```bash
export GGML_OPENVINO_DEVICE=GPU
# MoE model: all experts on the CPU
./build/ReleaseOV/bin/llama-server -m ~/models/gpt-oss-20b-Q4_K_M.gguf -c 4096 --cpu-moe
```

```bash
export GGML_OPENVINO_DEVICE=GPU
# Dense model: 8 layers on the GPU, the others on the CPU
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024 -ngl 8
```

Verify, with `-lv 4`:

- The `load_tensors` lines show a `CPU_Mapped` and an `OPENVINO1` model buffer. The `OPENVINO1` buffer gets smaller when more of the model is on the CPU.
- The `sched_reserve: graph:` line shows `splits = <N>` with N greater than 1. With the whole model on the GPU, it is 1.

Notes:

- The split costs speed, most of all in prompt processing. Keep as much of the model on the GPU as fits.
- Each part of the graph compiles on its own during the first prompt. Later prompts reuse the compiled parts, also when their length differs. Exceptions: Gemma 3 and Gemma 4 with `-ngl`, and models with recurrent layers (Qwen3.5, Qwen3.6, Nemotron 3). See the limits below.
- `-nkvo` keeps the KV cache in RAM. The attention still runs on the GPU.
- The [compiled model cache](#cpu-and-gpu) works here too, with one entry for each compiled part. Keep the same split in later runs.
- The text can differ a little from a run with the whole model on the GPU, because the CPU backend computes a part of it.
- Limits: [Known Limitations, GPU](../../../../docs/backend/OPENVINO.md#gpu). How it works: [Split graphs](README.md#split-graphs-cpu-layers).
- NPU: these options do not move work to the CPU. See [Known Limitations, NPU](../../../../docs/backend/OPENVINO.md#npu).

## Accuracy and quantization tuning

Use when: a quantized model gives less accurate output than expected, or you trade accuracy for speed or memory.

The defaults fit most models. Pick the setting for your case. The values and the defaults: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning).

| Case | Setting |
|---|---|
| GPU, `Q4_K_M` file: `Q6_K`, `Q5_K`, `Q4_K`, `Q5_1` and `Q5_0` weights in 4 bits (group size 64), dense `Q8_0` weights in 8 bits | `GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all` |
| CPU or GPU: higher accuracy, at a lower speed | `GGML_OPENVINO_EXACT_ZERO_POINT=1` |
| GPU: higher accuracy, at a smaller speed cost | `GGML_OPENVINO_ZP_CORRECTION=1` (already the default for `Q4_1` weights) |
| GPU, `Q4_1` file: higher speed, lower accuracy | `GGML_OPENVINO_ZP_CORRECTION=0` |
| GPU, long prompts | `GGML_OPENVINO_ROPE_SINCOS=device_f32` |
| NPU: a smaller `Q6_K` token embedding (can lower accuracy) | `GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT=q4_0_128` |
| NPU, `Q8_0` weights: faster decode, lower accuracy | `GGML_OPENVINO_NPU_REQUANT_POLICY=group-128` |
| NPU, `Q4_K_M` embedding model: higher accuracy | `GGML_OPENVINO_NPU_REQUANT_POLICY=int8` |
| CPU: try it for faster decode | `GGML_OPENVINO_MANUAL_GQA_ATTN=1` |
| Qwen3.5 on the Panther Lake NPU (for example `Qwen_Qwen3.5-2B-Q4_K_M.gguf`): try it | `GGML_OPENVINO_GDN_DECOMPOSE=1` |

Verify: compare the greedy output without and with the setting. For a number, measure the [perplexity](#perplexity).

```bash
# The setting (here GGML_OPENVINO_EXACT_ZERO_POINT=1) goes in front of the second command only
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 32 --temp 0 -no-cnv -p "The capital of France is"
GGML_OPENVINO_DEVICE=GPU GGML_OPENVINO_EXACT_ZERO_POINT=1 ./build/ReleaseOV/bin/llama-completion \
    -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512 -n 32 --temp 0 -no-cnv -p "The capital of France is"
```

Notes:

- To run the CPU in FP16, as the GPU and the NPU compute, see [Profiling and debug dumps](#profiling-and-debug-dumps).

### NPU weight precision

Use when: you run a `Q8_0` file, a `Q4_K_M` file with `Q8_0` tensors (for example Qwen3.5), a `Q4_K_M` embedding model, or a small `Q4_K_M` model on the NPU.

- The default NPU weight layouts: [Supported Model Precisions](../../../../docs/backend/OPENVINO.md#supported-model-precisions). Exceptions (token embedding, output weight, weights with fewer than 16 rows): [Weight layouts](README.md#weight-layouts).
- `GGML_OPENVINO_NPU_REQUANT_POLICY` changes the layouts. Values: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning).

```bash
export GGML_OPENVINO_DEVICE=NPU
# Default: Q8_0 weights in 8 bits. Faster prompt processing and lower perplexity, slower decode.
./build/ReleaseOV/bin/llama-bench -m ~/models/Llama-3.2-1B-Instruct-Q8_0.gguf -p 256 -n 64
# Q8_0 weights in 4 bits: faster decode, higher perplexity
GGML_OPENVINO_NPU_REQUANT_POLICY=group-128 ./build/ReleaseOV/bin/llama-bench -m ~/models/Llama-3.2-1B-Instruct-Q8_0.gguf -p 256 -n 64
# Every quantized weight in 8 bits, for example a Q4_K_M embedding model
GGML_OPENVINO_NPU_REQUANT_POLICY=int8 ./build/ReleaseOV/bin/llama-embedding -m ~/models/<embedding-model>-Q4_K_M.gguf -p "Hello world"
# Every quantized weight in 8 bits, for a small Q4_K_M model: perplexity close to the ggml CPU backend, slower decode
GGML_OPENVINO_NPU_REQUANT_POLICY=int8 ./build/ReleaseOV/bin/llama-perplexity -m ~/models/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf -f wikitext-2-raw/wiki.test.raw -c 512 -b 512 -ub 512 --chunks 4
```

Measured on the NPU of an Intel(R) Core(TM) Ultra 7 356H (Panther Lake, 16 GB), OpenVINO 2026.5.0, with `llama-perplexity -f wikitext-2-raw/wiki.test.raw -c 256 -b 256 --chunks 16`. The reference is the ggml CPU backend (`-dev none`):

| Model | `Q8_0` weights | Perplexity | ggml CPU perplexity |
|---|---|---|---|
| Llama-3.2-1B-Instruct-Q8_0 | 8-bit (default) | 19.61 | 19.50 |
|  | 4-bit (`group-128`) | 24.45 |  |
| Qwen3-1.7B-Q8_0 | 8-bit (default) | 21.26 | 20.76 |
|  | 4-bit (`group-128`) | 27.61 |  |
| Llama-3.2-3B-Instruct-Q8_0 | 8-bit (default) | 14.77 | 14.79 |
|  | 4-bit (`group-128`) | 15.98 |  |

Notes:

- To find the `Q8_0` tensors of a file, list its tensor types, for example with `gguf-py`: `python3 gguf-py/gguf/scripts/gguf_dump.py <model>.gguf | grep Q8_0`.
- Small `Q4_K_M` models lose the most accuracy with the default 4-bit weights, for example Qwen3-0.6B, Qwen3.5-0.8B, Llama-3.2-1B and gemma-4-E2B. With `int8`, the perplexity of Qwen3.5-0.8B, Qwen3.5-2B and gemma-4-E2B is close to the ggml CPU backend.
- `int8` on a `Q4_K_M` model: prompt processing is usually faster, and decode is slower. The decode cost depends on the model and on the NPU: Lunar Lake and Panther Lake differ.

## NPU tuning

Use when: you trade the first load time, the RAM, the speed and the accuracy on the NPU.

The defaults fit most models. For the exceptions, see [Known Limitations](../../../../docs/backend/OPENVINO.md#known-limitations). Each row changes one default. You can use settings from different rows together.

| Setting | First load | RAM | Prompt speed | Decode speed | Accuracy |
|---|---|---|---|---|---|
| `GGML_OPENVINO_NPU_CONFIG=NPUW_LLM_GENERATE_HINT=BEST_PERF` | longer | same or a little higher | same | faster | same, better decode on Gemma 4 E2B |
| `GGML_OPENVINO_PREFILL_CHUNK_SIZE=512` (the default with `GATED_DELTA_NET`) | same or longer | same | faster | same | same |
| `GGML_OPENVINO_PREFILL_CHUNK_SIZE=128` | shorter | same | slower | same | same |
| `GGML_OPENVINO_NPU_KV_ON_DEMAND=1` | same or longer | same or a little lower | same, a little faster at a long context | same at a short context, faster at a long one | same |
| `GGML_OPENVINO_NPU_REQUANT_POLICY=channel-wise` | shorter | a little lower | faster | faster | lower |
| `GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT=q4_0_128` | same or longer | a little lower | same | same or faster | lower on some models |
| `GGML_OPENVINO_RELEASE_WEIGHTS=1` or `GGML_OPENVINO_MEMORY_OPTIMIZE=1` | same | peak a little lower, much lower after the load | same or a little slower | same or a little slower | same |
| `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, first run | same | higher | same | same | same |
| `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, later runs | much shorter | lower | same | same | same |
| `GGML_OPENVINO_SELF_CONTAINED_MMAP=1` with the cache, later runs | much shorter | much lower | same | same | same |

Fastest prompt and decode, compiled once:

```bash
export GGML_OPENVINO_DEVICE=NPU
export GGML_OPENVINO_NPU_CONFIG="NPUW_LLM_GENERATE_HINT=BEST_PERF"
export GGML_OPENVINO_PREFILL_CHUNK_SIZE=512
export GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=$HOME/ov_cache
# First run: compiles and writes the cache. The cache takes disk space.
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
# Later runs: same settings, a short load and a lower RAM peak
export GGML_OPENVINO_SELF_CONTAINED_MMAP=1
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

Verify: with `-lv 4`, the `ggml-openvino: settings from the environment:` line lists the variables in effect, and the log shows `GGML OpenVINO: NPU config override NPUW_LLM_GENERATE_HINT=BEST_PERF`.

Notes:

- What each variable does: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning), [Memory optimization](OpenVINO-ENV-VARS.md#memory-optimization), [NPU decode hint](#npu-decode-hint), [Lower memory use](#lower-memory-use).
- The first run that writes the cache needs more RAM than a run without the cache.
- `NPUW_FUNCALL_ASYNC=NO,COMPILATION_NUM_THREADS=1` in `GGML_OPENVINO_NPU_CONFIG`: on the tested dense models, the RAM peak stays the same and decode is slower. These properties are for large MoE models: [Qwen3.6-35B-A3B on the NPU](#qwen36-35b-a3b-on-the-npu).
- `GGML_OPENVINO_NPU_KV_ON_DEMAND=1`: the gain grows with the context, because the KV cache is no longer copied as a whole window on every token. It helped the Qwen3.5 models from 0.8B to 9B and Qwen3.6-35B-A3B at a context of 8192 tokens, and not at 1024. `llama-perplexity` fails with it. See [KV windows on the NPU](README.md#kv-windows-on-the-npu).
- Check the accuracy of a setting with the [perplexity](#perplexity) against the ggml CPU backend.

## Large MoE models

### Qwen3.6-35B-A3B on the NPU

Use when: you run Qwen3.6-35B-A3B, or another MoE model with a softmax router and SwiGLU experts, on the NPU.

Requirements:

- A 32 GB system, and a small context. The model needs nearly all of the RAM. The backend and NPUW each hold a copy of the weights (about 18 GB each). The NPU can address 18 GB of the shared memory.
- Tested with `Qwen_Qwen3.6-35B-A3B-Q4_0.gguf` on Panther Lake (Windows) and Lunar Lake (Windows, Ubuntu) systems with 32 GB.
- The MoE support of NPUW runs only the routed experts for each token, with the router on the host.
- Experimental: `GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED=1` selects the experts on the device in the decode graph. Do not use it on Lunar Lake: the generated text is unstable. See its note in [Experimental options](OpenVINO-ENV-VARS.md#experimental-options).

Linux:

```bash
export GGML_OPENVINO_DEVICE=NPU
export GGML_OPENVINO_PREFILL_CHUNK_SIZE=128
# NPUW_WEIGHTS_BANK_ALLOC=CPU: keep the NPUW copy of the weights in RAM that the CPU allocates,
#   not in the NPU-addressable memory, at some cost in speed.
# NPUW_FUNCALL_ASYNC=NO and COMPILATION_NUM_THREADS=1: lower the memory peak.
export GGML_OPENVINO_NPU_CONFIG="NPUW_WEIGHTS_BANK_ALLOC=CPU,NPUW_FUNCALL_ASYNC=NO,COMPILATION_NUM_THREADS=1"
# --fit-target 16384: the NPU reports almost all of the RAM on Linux,
# so --fit (on by default) keeps every weight in the backend, and a 32 GB system swaps heavily.
# With a 16384 MiB target, --fit leaves part of the expert weights in the memory-mapped model file.
# The graph still runs on the NPU alone.
./build/ReleaseOV/bin/llama-cli -m ~/models/Qwen_Qwen3.6-35B-A3B-Q4_0.gguf -c 256 --fit-target 16384
```

Windows (Command Prompt):

```bat
REM No --fit-target: the NPU reports 16 GB on Windows, so --fit leaves part of the expert weights
REM in the memory-mapped model file without it.
set GGML_OPENVINO_DEVICE=NPU
set GGML_OPENVINO_PREFILL_CHUNK_SIZE=128
set GGML_OPENVINO_NPU_CONFIG=NPUW_WEIGHTS_BANK_ALLOC=CPU,NPUW_FUNCALL_ASYNC=NO,COMPILATION_NUM_THREADS=1
build\ReleaseOV\bin\llama-cli.exe -m C:\models\Qwen_Qwen3.6-35B-A3B-Q4_0.gguf -c 256
```

Notes:

- The backend sets `NPUW_MOE_POOL_SIZE=0` for MoE models. Keep it: without it, the load can hang on a 32 GB system. For the expert size in prefill, see `GGML_OPENVINO_NPU_MOE_TOKEN_CHUNK` in [NPU](OpenVINO-ENV-VARS.md#npu).
- `NPU_COMPILER_TYPE` can stay unset: the backend then selects the compiler for Qwen3.6, see [NPU plugin properties](OpenVINO-ENV-VARS.md#npu-plugin-properties). `NPU_COMPILER_TYPE=PREFER_PLUGIN` gives the same result.
- `llama-perplexity` with this model: see [Perplexity](#perplexity).
- A longer context can fail at inference with `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY` on Windows. Also set `GGML_OPENVINO_COMPILE_MEM_SPILL=1` and `GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB=256`: the compute buffer then leaves Level Zero host memory. See the notes in [Memory optimization](OpenVINO-ENV-VARS.md#memory-optimization).

### MoE models on the GPU

Use when: a MoE model on the GPU gives wrong output or processes prompts slowly.

granitemoe models (for example `granite-3.1-1b-a400m`) can give wrong output (one repeated token) after a short prompt. Turn the fused MoE op off:

```bash
# The output is correct, but prompt processing is much slower.
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_MOE_OP=0
# Only for a file with Q5_1 experts
# export GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all
./build/ReleaseOV/bin/llama-cli -m ~/models/<granitemoe-model>.gguf -c 1024
```

`Q5_0` and `Q3_K` experts do not use the fused MoE op. Convert them to 4 bits for faster prompt processing. A `Q4_K_M` file can also have `Q5_0` experts, when the row width is not a multiple of 256.

```bash
# Not for granitemoe models: the fused MoE op gives wrong output there.
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all
./build/ReleaseOV/bin/llama-cli -m ~/models/<moe-model>.gguf -c 1024
```

Verify: the answer is text, not one token repeated.

A MoE model that does not fit in the free GPU memory: [Part of a model on the CPU](#part-of-a-model-on-the-cpu).

Other MoE limitations on the GPU: [Known Limitations](../../../../docs/backend/OPENVINO.md#known-limitations).

## Speculative decoding

### Qwen MTP on the CPU and the GPU

- Use a GGUF file that contains the MTP weights. MTP does not run on the NPU.
- With a small model on the GPU, MTP can be slower than normal decoding. Compare the speed with a run without `--spec-type`.
- Why the Qwen3.6-35B-A3B commands set `GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all`: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning).
- Internals: [Qwen MTP and recurrent replay](QWEN-MTP.md).

One slot:

```bash
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all
# Keep GGML_OPENVINO_KV_SLICE at its default (1)
./build/ReleaseOV/bin/llama-server -m ~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf --spec-type draft-mtp --spec-draft-n-max 2 -np 1
```

Several slots:

```bash
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all
# Several slots: the unified KV cache is the recommended layout on the GPU
./build/ReleaseOV/bin/llama-server -m ~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf --spec-type draft-mtp --spec-draft-n-max 2 \
    -np 4 --kv-unified
```

A small model on the CPU:

```bash
export GGML_OPENVINO_DEVICE=CPU
./build/ReleaseOV/bin/llama-server -m ~/models/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf -c 8192 --spec-type draft-mtp --spec-draft-n-max 2 -np 1
```

Verify:

- The server log shows `draft acceptance = <ratio> (<N> accepted / <M> generated)` in the timing summary of each request. With `LLAMA_TRACE=1`, it also shows `accepted <N>/<M> draft tokens` for each step.
- Test the replay with one and with four active sequences. `test-backend-ops` does not cover the OpenVINO replay path. Send four requests at the same time to the server with `-np 4`:

```bash
for i in 1 2 3 4; do
  curl -s -X POST "http://localhost:8080/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Count from 1 to 20"}],"max_tokens":100}' &
done
wait
```

### DFlash, DSpark and EAGLE3 draft models

- The draft model is a second GGUF file that was trained for the target model. Pass it with `-md`. `--spec-type draft-dflash` also runs DFlash2 files.
- Draft models run on the CPU and the GPU, not on the NPU. Nemotron 3.5 with a draft model does not work yet.
- Keep the draft model on the device of the target model: do not pass `-devd none`. A DFlash draft uses weights of the target model.
- With a small model, a draft can be slower than normal decoding. Compare the speed with a run without `-md` and `--spec-type`.

A small model with a DSpark draft on the GPU (or the CPU):

```bash
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-server -m ~/models/LFM3-1.7B-Q4_K_M.gguf -md ~/models/LFM3-1.7B-DSpark-Q8_0.gguf \
    --spec-type draft-dspark --spec-draft-n-max 4 -c 2048 -np 1
```

gpt-oss-20b with an EAGLE3 draft on the GPU:

```bash
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-server -m ~/models/gpt-oss-20b-Q4_K_M.gguf -md ~/models/EAGLE3-gpt-oss-20b.gguf \
    --spec-type draft-eagle3 --spec-draft-n-max 5 -c 4096 -np 1 --jinja
```

A 30B model with a DFlash draft on the GPU:

```bash
# Needs a 64 GB system
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_COMPILE_MEM_SPILL=1
# export GGML_OPENVINO_ROPE_SINCOS=device_f32   # for long prompts
./build/ReleaseOV/bin/llama-server -m ~/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    -md ~/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash --spec-draft-n-max 4 -c 2048 -np 1
```

Verify: the server log shows `draft acceptance = <ratio>` in the timing summary of each request.

## Image input

Use when: you send an image or an audio file with the prompt. Image and audio input are experimental. The CLI examples use the CPU or GPU. For image input on the NPU, use the server examples for [Gemma 4 E2B](#gemma-4-e2b-on-the-npu) or [Qwen3-VL 4B](#qwen3-vl-4b-on-the-npu).

- Internals: [Multimodal](README.md#multimodal). Limitations: [Known Limitations](../../../../docs/backend/OPENVINO.md#known-limitations).
- The projector (mmproj) file is in the same Hugging Face repository as the model. See [Models used](#models-used).
- On the CPU and the GPU, llama-server with four slots was validated with the unified and the split KV cache. The NPU examples use one slot.

Gemma 4 E2B image input on the GPU (or the CPU):

```bash
# The model writes its reasoning before the answer.
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-mtmd-cli -m ~/models/google_gemma-4-E2B-it-Q4_K_M.gguf \
    --mmproj ~/models/mmproj-google_gemma-4-E2B-it-f16.gguf --jinja -c 4096 \
    --image tools/mtmd/test-1.jpeg -p "What is the headline of this newspaper?"
```

Gemma 4 E2B audio input on the GPU (or the CPU):

```bash
# Needs a 32 GB system.
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-mtmd-cli -m ~/models/google_gemma-4-E2B-it-Q4_K_M.gguf \
    --mmproj ~/models/mmproj-google_gemma-4-E2B-it-f16.gguf --jinja -c 4096 \
    --audio tools/mtmd/test-2.mp3 -p "Transcribe the audio."
```

Qwen3-VL-4B image input on GPU:

```bash
# --image-max-tokens 256 keeps the image prefill within the memory of a 16 GB system.
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-mtmd-cli -m ~/models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
    --mmproj ~/models/mmproj-F16.gguf --jinja -c 4096 --image-max-tokens 256 \
    --image tools/mtmd/test-1.jpeg -p "Describe this image in one sentence."
```

Verify: `tools/mtmd/test-1.jpeg` is a newspaper page with the headline "MEN WALK ON MOON". The answer names the headline or the moon landing. `tools/mtmd/test-2.mp3` starts with "The New York Times from July 21st, 1969".

### Gemma 4 E2B on the NPU

Tested on Windows with OpenVINO 2026.5.1 and Intel AI Boost NPU 5010. Put the [Unsloth Gemma 4 E2B `Q4_0` model and its matching `mmproj-F16.gguf`][hf-gemma4-unsloth] in `C:\models\gemma4`. Do not use the identically named Qwen projector.

In a fresh PowerShell session with OpenVINO set up, leave both `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` and `GGML_OPENVINO_CACHE_DIR` unset. Keep projector offload enabled.

```powershell
$env:GGML_OPENVINO_DEVICE = 'NPU'
$env:GGML_OPENVINO_PREFILL_CHUNK_SIZE = '512'
$env:GGML_OPENVINO_NPU_HOST_GATHER = '1'
$env:GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT = 'q8_0_c'
$env:GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB = '128'
$env:GGML_OPENVINO_REDUCE_COMPILE_MEM = '1'
$env:GGML_OPENVINO_KV_ONLY_PREFILL = '1'
.\build\ReleaseOV\bin\llama-server.exe -m C:\models\gemma4\gemma-4-E2B-it-Q4_0.gguf `
    --mmproj C:\models\gemma4\mmproj-F16.gguf -c 4096 -np 1 -b 3072 -ub 1024 -fa 1 `
    --ctx-checkpoints 0 --cache-ram 0 --reasoning off --port 8080 -lv 4
```

[Send a JPEG to the server](#send-a-jpeg-to-the-server).

### Qwen3-VL 4B on the NPU

Put the [Unsloth Qwen3-VL 4B Instruct model and its F16 projector][hf-qwen3vl] in `C:\models\qwen3vl`. The Gemma projector has the same file name but is not compatible. Use a fresh PowerShell session with OpenVINO set up. Leave `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` and `GGML_OPENVINO_CACHE_DIR` unset.

```powershell
$env:GGML_OPENVINO_DEVICE = 'NPU'
$env:GGML_OPENVINO_PREFILL_CHUNK_SIZE = '512'
$env:GGML_OPENVINO_NPU_HOST_GATHER = '1'
$env:GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT = 'q8_0_c'
$env:GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB = '128'
$env:GGML_OPENVINO_REDUCE_COMPILE_MEM = '1'
$env:GGML_OPENVINO_KV_ONLY_PREFILL = '1'
$env:GGML_OPENVINO_KV_SLICE = '256'
$env:GGML_OPENVINO_NPU_DECODE_UNFOLD = '1'
$env:GGML_OPENVINO_NPU_ENCODER_CONFIG = 'NPU_DISABLE_IDLE_MEMORY_PRUNING=YES'
.\build\ReleaseOV\bin\llama-server.exe -m C:\models\qwen3vl\Qwen3-VL-4B-Instruct-Q4_K_M.gguf `
    --mmproj C:\models\qwen3vl\mmproj-F16.gguf -c 4096 -np 1 -b 3072 -ub 1024 -fa 1 `
    --ctx-checkpoints 0 --cache-ram 0 --no-cache-prompt --reasoning off --port 8080 -lv 4
```

`GGML_OPENVINO_KV_SLICE=256` sets the smallest KV window, not a limit on image tokens. The server builds decode graphs for larger windows in memory even without a disk cache. Keep projector offload enabled to run the vision encoder on the NPU. With `--no-cache-prompt`, sending the same request again tests a new image encode instead of reusing a prompt prefix.

On Windows with OpenVINO 2026.5.1, NPU 5010 and driver 32.0.201.14231, the second image request failed inside the Level Zero driver with the default idle memory policy. Repeated requests succeeded with `NPU_DISABLE_IDLE_MEMORY_PRUNING=YES`. The encoder sets this property at compile time, but it affects the whole NPU context and can retain more memory while idle. Use it only on a driver that lists the property in `hello_query_device`.

### Send a JPEG to the server

For either NPU example, check for `OpenVINO: using device NPU` and `mtmd_backends: using OPENVINO backend`. Once the server is listening, send a JPEG from another PowerShell session:

```powershell
$jpeg = [Convert]::ToBase64String([IO.File]::ReadAllBytes('C:\models\dog.jpg'))
$content = @(
    @{ type = 'image_url'; image_url = @{ url = "data:image/jpeg;base64,$jpeg" } }
    @{ type = 'text'; text = 'What is in this picture?' }
)
$body = @{
    messages = @(@{ role = 'user'; content = $content })
    temperature = 0; max_tokens = 384; cache_prompt = $false
} | ConvertTo-Json -Depth 8 -Compress
$reply = Invoke-RestMethod -Uri 'http://localhost:8080/v1/chat/completions' -Method Post `
    -ContentType 'application/json' -Body $body -TimeoutSec 900
$reply.choices[0].message.content
```

The first image compiles the encoder and the image-embedding graphs. The server reuses the compiled encoder in memory for the same patch grid, and keeps the last eight grids. A new grid compiles again, even with the same prompt.

## Embeddings and perplexity

### Embeddings

Limitations: [Known Limitations](../../../../docs/backend/OPENVINO.md#known-limitations).

```bash
export GGML_OPENVINO_DEVICE=GPU   # or CPU, or NPU
./build/ReleaseOV/bin/llama-embedding -m ~/models/Qwen3-Embedding-0.6B-Q8_0.gguf -p "Hello world"
```

NPU:

```bash
export GGML_OPENVINO_DEVICE=NPU
# BERT-style models (bge-m3, nomic-embed-text) compile again when the input length differs from the last one (a few seconds)
./build/ReleaseOV/bin/llama-embedding -m ~/models/Qwen3-Embedding-0.6B-Q8_0.gguf -p "Hello world"
# A Q4_K_M embedding model: keep its weights in 8 bits, for embeddings closer to the CPU ones
GGML_OPENVINO_NPU_REQUANT_POLICY=int8 ./build/ReleaseOV/bin/llama-embedding -m ~/models/<embedding-model>-Q4_K_M.gguf -p "Hello world"
```

Verify: compare with the ggml CPU backend (`-dev none`). Add `--embd-output-format json` to both commands and compute the cosine similarity of the two vectors.

### Reranking

Use when: you score documents against a query with a reranking model.

```bash
export GGML_OPENVINO_DEVICE=GPU   # or CPU, or NPU
# One pair per line: the query, a tab, the document
printf 'What is the capital of France?\tThe giant panda is a bear species endemic to China.\nWhat is the capital of France?\tParis is the capital and most populous city of France.\n' > pairs.txt
./build/ReleaseOV/bin/llama-embedding -m ~/models/bge-reranker-v2-m3-Q8_0.gguf --pooling rank --embd-normalize -1 -p "$(cat pairs.txt)"
```

```bash
# llama-server: the /v1/rerank endpoint, one slot
./build/ReleaseOV/bin/llama-server -m ~/models/bge-reranker-v2-m3-Q8_0.gguf --rerank -c 512 -np 1 --port 8080 &
# Wait until the model is loaded
until curl -sf http://localhost:8080/health > /dev/null; do sleep 1; done
curl -s http://localhost:8080/v1/rerank -H 'Content-Type: application/json' -d '{"query": "What is the capital of France?", "documents": ["The giant panda is a bear species endemic to China.", "Paris is the capital and most populous city of France."]}'
```

```bash
# Qwen3-Reranker on the NPU: pairs that add up to more than 256 tokens need a prefill chunk at least as long as all pairs together
GGML_OPENVINO_DEVICE=NPU GGML_OPENVINO_PREFILL_CHUNK_SIZE=512 ./build/ReleaseOV/bin/llama-embedding \
    -m ~/models/qwen3-reranker-0.6b-q8_0.gguf --pooling rank --embd-normalize -1 -p "$(cat pairs.txt)"
```

Verify: the second document (Paris) gets the highest score.

### Perplexity

Use when: you measure the accuracy of a model or a setting.

Download the WikiText-2 test set once. The script writes `wikitext-2-raw/wiki.test.raw`:

```bash
./scripts/get-wikitext-2.sh
```

CPU or GPU:

```bash
export GGML_OPENVINO_DEVICE=GPU   # or CPU
./build/ReleaseOV/bin/llama-perplexity -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -f wikitext-2-raw/wiki.test.raw -c 512
```

NPU. The rules for `-b`, `-ub` and `-c` are in the `llama-perplexity` limitation of [NPU](../../../../docs/backend/OPENVINO.md#npu).

```bash
# -b 1024: equal to -c. -ub 256: the default prefill chunk size.
export GGML_OPENVINO_DEVICE=NPU
./build/ReleaseOV/bin/llama-perplexity -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -f wikitext-2-raw/wiki.test.raw -c 1024 -b 1024 -ub 256
```

NPU, MoE models such as Qwen3.6-35B-A3B:

```bash
# -c 256: twice the chunk size of 128. -b 256: equal to -c.
export GGML_OPENVINO_DEVICE=NPU
export GGML_OPENVINO_PREFILL_CHUNK_SIZE=128
./build/ReleaseOV/bin/llama-perplexity -m ~/models/Qwen_Qwen3.6-35B-A3B-Q4_0.gguf \
    -f wikitext-2-raw/wiki.test.raw -c 256 -b 256
```

- Memory settings for this model on a 32 GB system: [Qwen3.6-35B-A3B on the NPU](#qwen36-35b-a3b-on-the-npu).

Verify: the last lines show `Final estimate: PPL = <value> +/- <error>`. A lower value is better.

## Profiling and debug dumps

Use when: you measure where the time goes, or find the cause of a wrong result or a failure. The variables are in [Debug output](OpenVINO-ENV-VARS.md#debug-output).

Execution timing of each graph:

```bash
# GGML_OPENVINO_PROFILING=1: timing. 2 or higher also turns on OpenVINO and OpenCL profiling.
# llama-simple prints the timing lines. llama-cli needs -lv 4, llama-bench needs -v.
export GGML_OPENVINO_DEVICE=GPU
export GGML_OPENVINO_PROFILING=1
./build/ReleaseOV/bin/llama-simple -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -n 50 "The story of AI is "
```

The lines `ggml-openvino: profile instance=... event=...` show where the compiled model of a graph comes from:

| Event | Meaning |
|---|---|
| `compiled` | Compiled now |
| `imported` | Read from the compiled model cache on disk |
| `instance_hit` | Reused from this llama.cpp context |
| `shared_hit` | Reused from another llama.cpp context of the same process |

Show the variables in effect (log verbosity 4):

```bash
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 8 -no-cnv -p "Hello" -lv 4 2>&1 | grep "settings from the environment"
```

Run the CPU in FP16, as the GPU and the NPU compute. This helps to debug the accuracy of a quantized model:

```bash
GGML_OPENVINO_DEVICE=CPU GGML_OPENVINO_CPU_CONFIG="INFERENCE_PRECISION_HINT=f16" \
    ./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512
```

Find out whether a default optimization causes a wrong result: turn it off and compare the greedy output. The switches: [Switches for default optimizations](OpenVINO-ENV-VARS.md#switches-for-default-optimizations).

```bash
export GGML_OPENVINO_DEVICE=NPU
./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 32 --temp 0 -no-cnv -p "The capital of France is"
GGML_OPENVINO_NPU_FAST_MASK=0 ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 32 --temp 0 -no-cnv -p "The capital of France is"
```

Dump the graphs:

```bash
# The GGML graph (cgraph_ov.txt) and the OpenVINO IR (.xml files with timestamps).
# The files go to the current directory.
GGML_OPENVINO_DUMP_CGRAPH=1 GGML_OPENVINO_DUMP_IR=1 \
    ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512 -n 4 -no-cnv -p "Hello"

# Shapes of each graph node, with * at the dynamic (token) dimension. Printed to stdout.
GGML_OPENVINO_DEBUG_DYNAMIC_DIMS=1 ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 4 -no-cnv -p "Hello" > dims.txt
```

Find unsupported ops:

```bash
# Log unsupported ops. The lines have the WARN level.
# The default log verbosity shows them (-lv 2 or higher).
GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1 ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 16 -no-cnv -p "Hello"

# What supports_op accepts and rejects: 1 = summary at exit, 2 = also each call
GGML_OPENVINO_LOG_SUPPORTS_OP=1 ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 16 -no-cnv -p "Hello" 2>&1 | grep ov-supports-op
```

Find the cause of a failed inference:

```bash
# Graph key and tensor shapes when an inference throws
GGML_OPENVINO_DIAG_GRAPH_IO=1 ./build/ReleaseOV/bin/llama-completion -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    -c 512 -n 16 -no-cnv -p "Hello" 2>&1 | grep DIAG
```

NPUW dumps. They need an OpenVINO developer build (`NPU_PLUGIN_DEVELOPER_BUILD`):

```bash
export GGML_OPENVINO_DEVICE=NPU
export GGML_OPENVINO_NPUW_DUMP_SUBS=YES
export GGML_OPENVINO_NPUW_DUMP_SUBS_DIR=/tmp/npuw_dump   # optional
./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512
```

List the properties of each OpenVINO device (NPU, GPU, CPU) with their current values. The OpenVINO sample `hello_query_device` prints them:

```bash
source /opt/intel/openvino/setupvars.sh
# Build the OpenVINO C++ samples in ~/openvino_cpp_samples_build (-b <dir> selects another directory)
"$INTEL_OPENVINO_DIR"/samples/cpp/build_samples.sh
# Print every property of every available device
~/openvino_cpp_samples_build/intel64/Release/hello_query_device
```

## Op tests and CI

Use when: you change a translator or an op check, or you reproduce a CI failure on Linux.

`test-backend-ops` compares each op on the OpenVINO device with the ggml CPU backend:

```bash
# All test cases of one op on the GPU
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops -o MUL_MAT
# -b selects one device by its ggml name (llama-cli --list-devices shows the names).
# With one GPU, the CPU is OPENVINO0 and the GPU is OPENVINO1. Only the device in GGML_OPENVINO_DEVICE runs ops.
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/test-backend-ops -b OPENVINO1 -o MUL_MAT
```

- A test case that the backend rejects prints `not supported`. `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1` logs the reason.
- The backend accepts some ops, for example `FLASH_ATTN_EXT`, only in the graph patterns of real models. Their other test cases print `not supported`.

Run the tests of the OpenVINO CI job:

```bash
source /opt/intel/openvino/setupvars.sh
# ./tmp/results: the logs. ./tmp/mnt: the model download directory.
GG_BUILD_OPENVINO=1 GGML_OPENVINO_DEVICE=GPU GG_BUILD_LOW_PERF=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt
```

- `ci/run.sh` builds in `build-ci-release`, then runs `ctest` and `test-backend-ops`. Without `GG_BUILD_LOW_PERF=1`, it also downloads models and runs the model tests.
- For the OpenVINO build, `ctest` skips `test-llama-archs`, `test-llama-context` and `test-fp8-kv`.
- With `GGML_OPENVINO_DEVICE=GPU`, `test-backend-ops` runs with one worker.

# OpenVINO Backend for llama.cpp

[OpenVINO](https://docs.openvino.ai/) is an open-source toolkit that optimizes and deploys AI inference on Intel hardware. The [OpenVINO backend](../../ggml/src/ggml-openvino) runs GGUF model files on **Intel(R) CPUs, GPUs and NPUs**. The model files and the rest of llama.cpp need no changes.

This page covers the build, the first run, the supported devices and models, the user variables and the known limitations. The other documents:

| Document | Contents |
|---|---|
| [Cookbook](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md) | Recipes, one for each task: build scripts, Docker, runs, cache, memory, MoE models, speculative decoding, image input, profiling |
| [Developer documentation](../../ggml/src/ggml-openvino/dev_doc/README.md) | Internals: how the backend works, source layout, compiled model cache, KV cache binding, weight layouts |
| [OpenVINO-ENV-VARS.md](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md) | Developer variables: debug output, optimization switches, experimental and memory options, plugin properties |
| [Qwen MTP and recurrent replay](../../ggml/src/ggml-openvino/dev_doc/QWEN-MTP.md) | Deep dive: Qwen MTP speculative decoding, recurrent replay and multi-slot draft sampling |
| [OpenVINO Backend Contributing Guide](https://github.com/ravi9/llamacpp-ov-dev-guide/blob/main/contributing-llamacpp-ov.md) | How to contribute to the backend |

## Contents

- [Quick Start](#quick-start)
  - [Prerequisites](#prerequisites)
  - [Install OpenVINO Runtime](#install-openvino-runtime)
  - [Build](#build)
  - [Run](#run)
  - [Other ways to get the backend](#other-ways-to-get-the-backend)
- [Supported Devices](#supported-devices)
- [Supported Model Precisions](#supported-model-precisions)
- [Supported llama.cpp Tools](#supported-llamacpp-tools)
- [Validated Models](#validated-models)
- [Configuration](#configuration)
  - [Basic](#basic)
  - [Plugin properties](#plugin-properties)
  - [Compiled model cache](#compiled-model-cache)
  - [Advanced tuning](#advanced-tuning)
  - [Deprecated](#deprecated)
  - [Developer variables](#developer-variables)
- [Known Limitations](#known-limitations)
  - [General](#general)
  - [GPU](#gpu)
  - [NPU](#npu)

## Quick Start

The steps below build llama.cpp with the OpenVINO backend and run a model on each device. [Other ways to get the backend](#other-ways-to-get-the-backend) are at the end of this section.

### Prerequisites

- Linux or Windows, with an Intel CPU, GPU or NPU.
- OpenVINO Runtime 2026.5.1 or later. See [Install OpenVINO Runtime](#install-openvino-runtime).
- GPU or NPU: the device drivers. See [Additional Configurations for Hardware Acceleration](https://docs.openvino.ai/2026/get-started/install-openvino/configurations.html).
- The build tools and OpenCL:

<details open>
<summary>Linux</summary>

```bash
# Build tools (Git, CMake, Ninja)
sudo apt-get update
sudo apt-get install -y build-essential libssl-dev libtbb12 cmake ninja-build python3-pip curl wget tar git
# OpenCL
sudo apt-get install -y ocl-icd-opencl-dev opencl-headers opencl-clhpp-headers intel-opencl-icd
```

</details>

<details>
<summary>Windows</summary>

1. Install [Microsoft Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) with the **Desktop development with C++** workload.
2. Install Git, Ninja and OpenCL:

   ```powershell
   # Windows PowerShell
   winget install Git.Git
   winget install Ninja-build.Ninja
   # Open a new PowerShell window here, so that git is on PATH
   # OpenCL with vcpkg, in C:\vcpkg
   cd C:\
   git clone https://github.com/microsoft/vcpkg
   cd vcpkg
   .\bootstrap-vcpkg.bat
   .\vcpkg install opencl
   # Optional: integrate vcpkg with Visual Studio and CMake
   .\vcpkg integrate install
   ```

</details>

### Install OpenVINO Runtime

Install OpenVINO Runtime 2026.5.1 from an archive file: [Linux](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-linux.html) | [Windows](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-windows.html). The CI, the Docker images, the release builds and the cookbook build scripts use this version.

- Windows: install OpenVINO in a path without spaces, such as `C:\Intel\openvino`. Some CMake and Ninja toolchains have quoting problems with `C:\Program Files (x86)\...`.
- Run the setupvars script of your shell in each new shell, also before you start the binaries: `setupvars.sh` in bash, `setupvars.bat` in Command Prompt, `& "C:\Intel\openvino\setupvars.ps1"` in PowerShell.

### Build

<details open>
<summary>Linux</summary>

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
# /opt/intel/openvino: the link that the cookbook Ubuntu build script creates. Change the path to your install directory.
source /opt/intel/openvino/setupvars.sh
# Check: setupvars.sh sets OpenVINO_DIR
echo $OpenVINO_DIR
cmake -B build/ReleaseOV -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON
cmake --build build/ReleaseOV --parallel
```

</details>

<details>
<summary>Windows</summary>

Run the commands in the x64 Native Tools Command Prompt for VS, so that the MSVC toolchain is on PATH.

```bat
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
REM C:\Intel\openvino: the directory junction that the cookbook Windows build script creates. Change the path to your install directory.
C:\Intel\openvino\setupvars.bat
cmake -B build\ReleaseOV -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON -DCMAKE_TOOLCHAIN_FILE=C:\vcpkg\scripts\buildsystems\vcpkg.cmake
cmake --build build\ReleaseOV --parallel
```

</details>

### Run

Download a model:

```bash
mkdir -p ~/models/
wget https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
     -O ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf
```

Run the model on one device. `GGML_OPENVINO_DEVICE` selects the device. `-c` sets the context size. The default context is the training context of the model, or less when `--fit` (on by default) lowers it to fit the free device memory.

```bash
# CPU
GGML_OPENVINO_DEVICE=CPU ./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

```bash
# GPU
GGML_OPENVINO_DEVICE=GPU ./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 1024
```

```bash
# NPU
GGML_OPENVINO_DEVICE=NPU ./build/ReleaseOV/bin/llama-cli -m ~/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -c 512
```

- The first run of a model compiles it for the device, so the start takes longer. On the NPU, this can take minutes for large models. Set `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` to keep the compiled model for later starts: [compiled model cache](#compiled-model-cache).
- GPU: when the model does not fit in the free GPU memory, `--fit` keeps a part of it on the CPU. Manual control: [Part of a model on the CPU](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#part-of-a-model-on-the-cpu).
- Windows, llama-server, llama-bench and NPU tuning: [Run on each device](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#run-on-each-device).

### Other ways to get the backend

- Prebuilt binaries: each llama.cpp [release](https://github.com/ggml-org/llama.cpp/releases) has OpenVINO builds for Ubuntu and Windows. They include the OpenVINO runtime. Install the GPU and NPU drivers separately.
- Docker images (prebuilt and local builds, GPU and NPU access, llama-server): [Docker](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#docker).
- One-step build scripts for Ubuntu and Windows: [Build from source](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#build-from-source).

## Supported Devices

- Intel CPUs
- Intel GPUs (integrated and discrete)
- Intel NPUs

The backend is validated on AI PCs with Intel(R) Core(TM) Ultra Series 2 (Lunar Lake) and Series 3 (Panther Lake). OpenVINO supports a wider range of [Intel hardware](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html).

Device selection:

- Select the OpenVINO device with `GGML_OPENVINO_DEVICE`, not with `-dev`. The default is the CPU.
- With several GPUs, OpenVINO names them `GPU.0`, `GPU.1`, and so on. Set one of these names. `GPU` alone is then not available.
- A device that is not available is an error. There is no fallback to the CPU. The error lists the available devices.
- `llama-cli --list-devices` shows the `GGML_OPENVINO_DEVICE=<value>` of each OpenVINO device. `(selected)` marks the active one.
- To split a model across GPUs, see [Multiple GPUs](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#multiple-gpus).
- GPU details: [OpenVINO GPU Device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html).

## Supported Model Precisions

The backend runs GGUF files with the weight types below. The table shows how each device stores the weights by default.

| GGUF type | CPU, GPU | NPU |
|---|---|---|
| `FP16`, `BF16` (on Intel Xeon) | unchanged | unchanged |
| `Q8_0` | GGUF layout | `Q8_0_C` |
| `Q4_0`, `Q4_1`, `Q4_K` | GGUF layout | `Q4_0_128` |
| `Q2_0` | GGUF layout (2-bit), see the notes | GGUF layout (2-bit) |
| `Q3_K` | GGUF values, one scale per 16 weights | `Q4_0_128` |
| `Q5_0`, `Q5_1` | 8-bit, GGUF scales per 32 weights | `Q4_0_128` |
| `Q5_K`, `Q6_K` | `Q8_0_C` | `Q4_0_128` |
| `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S` | `Q4_1_64`, or `Q8_0_C` when the row width is not a multiple of 64 | `Q4_0_128` |

Notes:

- NPU: `Q4_0_128` becomes `Q4_0_C` when the row width is not a multiple of 128.
- GPU: `Q2_0` weights become 4-bit, except ternary weights with a group size of 128.
- `GGML_OPENVINO_REQUANT_KQUANT` (CPU, GPU) and `GGML_OPENVINO_NPU_REQUANT_POLICY` (NPU) select other layouts. See [Advanced tuning](#advanced-tuning).
- `Q4_K_M` files mix `Q4_K` tensors with `Q6_K` tensors, and sometimes `Q5_K` or `Q8_0` tensors (for example Qwen3.5).
- Exceptions (token embedding, output weight, GPU MoE experts, NPU weights with fewer than 16 rows, NPU host gather) and the layout names: [Weight layouts](../../ggml/src/ggml-openvino/dev_doc/README.md#weight-layouts).

## Supported llama.cpp Tools

The OpenVINO backend works with the standard llama.cpp tools below. Tool coverage differs between CPU, GPU and NPU. See [Known Limitations](#known-limitations).

- llama-bench
- llama-cli
- llama-completion
- llama-embedding
- llama-mtmd-cli (image and audio input, experimental)
- llama-perplexity
- llama-server
- llama-simple

## Validated Models

The table shows the test status of each model on each device. The backend is expected to work on more [devices](#supported-devices), [model precisions](#supported-model-precisions), [llama.cpp tools](#supported-llamacpp-tools) and model architectures.

**Legend and test configuration:**
- **Status:** ✓ = Passed | ~ = Accuracy issues | ✗ = Failed or Unsupported
- **Test:** `llama-cli` with `Q4_K_M` files. The embedding models run with `llama-embedding` and `Q8_0` files, and pass at a cosine similarity of at least 0.99 with the ggml CPU backend. The reranking models run with `llama-embedding --pooling rank` and `llama-server --rerank`, and pass when the scores rank the documents as the ggml CPU backend does.
- **Vision models:** each cell shows the status with text input. For image and audio input, see [Known Limitations](#known-limitations).
- **Execution mode:** stateless (default) on every device.
- **Validation system:** Intel(R) Core(TM) Ultra 7 258V (Lunar Lake) | 32 GB RAM | Ubuntu 26.04.1 | OpenVINO 2026.5.1 | Intel Graphics Compiler 2.43.9 | Intel OpenCL GPU Driver 26.44.40734.8-0 | Intel NPU Driver 1.39.1.
- **Embedding and reranking models:** Intel(R) Core(TM) Ultra 7 356H (Panther Lake) | 16 GB RAM | OpenVINO 2026.5.0, with the same drivers.
- See [Known Limitations](#known-limitations) for context on observed failures.

<details open>
<summary>Validated models</summary>

| Model | CPU | GPU | NPU |
| :--- | :---: | :---: | :---: |
| [bartowski/Llama-3.2-1B-Instruct-Q4_K_M](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Llama-3.2-3B-Instruct-Q4_K_M](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Meta-Llama-3.1-8B-Instruct-Q4_K_M](https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [Qwen/qwen2.5-1.5b-instruct-q4_k_m](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [Qwen/qwen2.5-coder-7b-instruct-q4_k_m](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Qwen_Qwen3-0.6B-Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Qwen_Qwen3-1.7B-Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF) | ✓ | ✓ | ✓ |
| [Qwen/Qwen3-4B-Q4_K_M](https://huggingface.co/Qwen/Qwen3-4B-GGUF) | ✓ | ✓ | ✓ |
| [lm-kit/Qwen3-8B-Q4_K_M](https://huggingface.co/lm-kit/qwen-3-8b-instruct-gguf) | ✓ | ✓ | ✓ |
| [unsloth/Qwen3-VL-4B-Instruct-Q4_K_M](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Qwen_Qwen3.5-0.8B-Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Qwen_Qwen3.5-2B-Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Qwen_Qwen3.5-4B-Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF) | ✓ | ✓ | ✓ |
| [lmstudio-community/Qwen3.5-9B-Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [unsloth/gemma-3-4b-it-Q4_K_M](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/google_gemma-4-E2B-it-Q4_K_M](https://huggingface.co/bartowski/google_gemma-4-E2B-it-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/google_gemma-4-E4B-it-Q4_K_M](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/gemma-4-12B-it-Q4_K_M](https://huggingface.co/bartowski/gemma-4-12B-it-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [bartowski/Phi-3-mini-4k-instruct-Q4_K_M](https://huggingface.co/bartowski/Phi-3-mini-4k-instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Phi-3.5-mini-instruct-Q4_K_M](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/microsoft_Phi-4-mini-instruct-Q4_K_M](https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [bartowski/Mistral-7B-Instruct-v0.3-Q4_K_M](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF) | ✓ | ✓ | ✓ |
| [QuantFactory/Ministral-3b-instruct.Q4_K_M](https://huggingface.co/QuantFactory/Ministral-3b-instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/Ministral-8B-Instruct-2410-Q4_K_M](https://huggingface.co/bartowski/Ministral-8B-Instruct-2410-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [bartowski/DeepSeek-R1-Distill-Llama-8B-Q4_K_M](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [ibm-granite/granite-4.0-350m-Q4_K_M](https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF) | ✓ | ✓ | ✓ |
| [ibm-granite/granite-4.0-micro-Q4_K_M](https://huggingface.co/ibm-granite/granite-4.0-micro-GGUF) | ✓ | ✓ | ✓ |
| [ibm-granite/granite-4.0-1b-Q4_K_M](https://huggingface.co/ibm-granite/granite-4.0-1b-GGUF) | ✓ | ✓ | ~ |
| [ibm-research/granite-3.2-8b-instruct-Q4_K_M](https://huggingface.co/ibm-research/granite-3.2-8b-instruct-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [HuggingFaceTB/smollm2-1.7b-instruct-q4_k_m](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [openbmb/MiniCPM-V-2_6-Q4_K_M](https://huggingface.co/openbmb/MiniCPM-V-2_6-gguf) | ✓ | ✓ | ✓ |
| [openbmb/MiniCPM-V-4_5-Q4_K_M](https://huggingface.co/openbmb/MiniCPM-V-4_5-gguf) | ✓ | ✓ | ✓ |
| [bartowski/tencent_Hunyuan-7B-Instruct-Q4_K_M](https://huggingface.co/bartowski/tencent_Hunyuan-7B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-Q4_K_M](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/prism-ml_Bonsai-8B-unpacked-Q4_K_M](https://huggingface.co/bartowski/prism-ml_Bonsai-8B-unpacked-GGUF) | ✓ | ✓ | ✓ |
| [LiquidAI/LFM2.5-2.6B-Q4_K_M](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) | ✓ | ✓ | ✓ |
| [bartowski/inclusionAI_Ling-mini-2.0-Q4_K_M](https://huggingface.co/bartowski/inclusionAI_Ling-mini-2.0-GGUF) | ✓ | ✓ | ✗ |
| [tiiuae/Falcon-H1-0.5B-Instruct-Q4_K_M](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct-GGUF) | ✓ | ✓ | ✗ |
|  |  |  |  |
| [Qwen/Qwen3-Embedding-0.6B-Q8_0](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) | ✓ | ✓ | ✓ |
| [ggml-org/bge-m3-Q8_0](https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF) | ✓ | ✓ | ✓ |
| [nomic-ai/nomic-embed-text-v1.5-Q8_0](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | ✓ | ✓ | ✓ |
|  |  |  |  |
| [gpustack/bge-reranker-v2-m3-Q8_0](https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF) | ✓ | ✓ | ✓ |
| [gpustack/jina-reranker-v2-base-multilingual-Q8_0](https://huggingface.co/gpustack/jina-reranker-v2-base-multilingual-GGUF) | ✓ | ✓ | ✓ |
| [ggml-org/Qwen3-Reranker-0.6B-Q8_0](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF) | ✓ | ✓ | ~ |

</details>

## Configuration

The backend needs no environment variable. It runs on the CPU with its defaults. Set `GGML_OPENVINO_DEVICE` to use the GPU or the NPU. All other variables are optional.

Value rules:

- The backend reads the variables once, at start. Unset or empty means the default.
- Boolean values are `1` (on) and `0` (off).
- A value that is not valid stops the backend. A `GGML_OPENVINO_*` name that the backend does not know gives a warning.
- `-lv 4` logs the variables in effect, on the `settings from the environment` line.

Example messages for a value that is not valid and for an unknown (misspelled) name:

```text
ggml-openvino: GGML_OPENVINO_EXACT_ZERO_POINT=yes is not valid, use 1 (on) or 0 (off)
ggml-openvino: unknown environment variable GGML_OPENVINO_DEVCE is ignored
```

Related recipes: [Lower memory use](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#lower-memory-use), [Accuracy and quantization tuning](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#accuracy-and-quantization-tuning), [NPU tuning](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-tuning), [Compiled model cache](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#compiled-model-cache).

### Basic

These variables select the device, turn on the compiled model cache, pass plugin properties and turn on profiling.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_DEVICE` | all | String | `CPU` | Target device: `CPU`, `GPU`, `NPU`, or `GPU.0`, `GPU.1` with several GPUs. See [Supported Devices](#supported-devices). |
| `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` | all | String | unset | Directory for the cache of compiled models. See [Compiled model cache](#compiled-model-cache). |
| `GGML_OPENVINO_NPU_CONFIG` | NPU | String | unset | OpenVINO properties for the NPU plugin. See [Plugin properties](#plugin-properties). |
| `GGML_OPENVINO_GPU_CONFIG` | GPU | String | unset | OpenVINO properties for the GPU plugin. See [Plugin properties](#plugin-properties). |
| `GGML_OPENVINO_CPU_CONFIG` | CPU | String | unset | OpenVINO properties for the CPU plugin. See [Plugin properties](#plugin-properties). |
| `GGML_OPENVINO_PROFILING` | all | Integer | `0` | `1` logs execution timing. `2` or higher also turns on OpenVINO and OpenCL profiling. |

Notes:

- `GGML_OPENVINO_DEVICE` also takes a list such as `GPU.0,GPU.1`. With `-sm layer`, the list splits a model across GPUs. See [Multiple GPUs](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#multiple-gpus).
- `GGML_OPENVINO_PROFILING` recipes: [Profiling and debug dumps](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#profiling-and-debug-dumps).

### Plugin properties

`GGML_OPENVINO_NPU_CONFIG`, `GGML_OPENVINO_GPU_CONFIG` and `GGML_OPENVINO_CPU_CONFIG` pass OpenVINO plugin properties to the device in their name. The backend uses the variable of the selected device only.

- Format: comma-separated `KEY=VALUE` pairs, for example `GGML_OPENVINO_NPU_CONFIG="NPU_COMPILER_TYPE=PLUGIN,COMPILATION_NUM_THREADS=4"`.
- Property names and values are those of OpenVINO, for example `YES` and `NO`. They are not the `1` and `0` of the `GGML_OPENVINO_*` variables.
- The backend applies the variable last, so it overrides the properties that the backend sets.
- Exceptions with `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`: the backend removes `CACHE_DIR`. On the CPU and the GPU, it also sets `CACHE_MODE=OPTIMIZE_SPEED`. On the NPU, it also removes `CACHE_MODE` and sets `NPUW_WEIGHTS_BANK`.
- OpenVINO checks the properties when the model loads. If it rejects one, the load fails and the error names the variable.
- The properties that the backend sets, and how it handles `NPU_COMPILER_TYPE` and `NPUW_LLM_GENERATE_HINT`: [NPU](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md#npu-plugin-properties), [GPU and CPU](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md#gpu-and-cpu-plugin-properties). Recipe: [NPU decode hint](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-decode-hint).
- All properties and their values: [NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html), [GPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html), [CPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html).

### Compiled model cache

The cache keeps compiled models on disk, so later starts of the same model load faster. `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` (see [Basic](#basic)) turns it on.

- Use the same model and the same settings in every run. A setting that changes the compiled graph is part of the cache key, for example a weight layout or a plugin property variable. With another value, the backend uses another cache entry and compiles the model again. In cache-only mode and with `GGML_OPENVINO_SELF_CONTAINED_MMAP=1`, a missing entry stops the run with an error.
- An update of OpenVINO, or of llama.cpp when it changes the OpenVINO backend, needs a new cache: the next start of each model compiles it again and takes longer, and a message tells you. In cache-only mode and with `GGML_OPENVINO_SELF_CONTAINED_MMAP=1`, run once without that setting to create the new cache.
- Each version writes its own subdirectory, and the backend does not delete the files of other versions. To free the disk space, delete the cache directory after an update: [After an update](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#after-an-update).
- Recipes: [Compiled model cache](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#compiled-model-cache).
- Internals and restrictions: [Compiled model cache](../../ggml/src/ggml-openvino/dev_doc/README.md#compiled-model-cache).

These variables change how the backend uses the cache:

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY` | CPU, GPU | Boolean | `0` | Require the cached model and skip the weight upload and the compilation. |
| `GGML_OPENVINO_SELF_CONTAINED_MMAP` | NPU | Boolean | `0` | Later runs only. Use the memory-mapped GGUF file as the model buffer, for a lower RAM peak. |
| `GGML_OPENVINO_CACHE_DIR` | all | String | unset | Directory for the cache of the OpenVINO plugin itself. |

Notes:

- `GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY` needs mmap loading and a model that runs fully on OpenVINO. It does not work for MoE models on the CPU. All requirements: [CPU and GPU](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#cpu-and-gpu).
- `GGML_OPENVINO_SELF_CONTAINED_MMAP` fails if a cached model is missing. Without `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, the backend ignores it.
- `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` is the recommended cache, not `GGML_OPENVINO_CACHE_DIR`.
- On the CPU and the GPU, `GGML_OPENVINO_CACHE_DIR` sets the plugin properties `CACHE_DIR` and `CACHE_MODE=OPTIMIZE_SIZE`. When `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` is set, the model graphs do not use it.
- On the NPU, `GGML_OPENVINO_CACHE_DIR` sets `NPUW_CACHE_DIR`.

### Advanced tuning

The defaults fit most models. The variables below trade one property for another, for example speed for accuracy. Which value to use for a model or a device: [Accuracy and quantization tuning](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#accuracy-and-quantization-tuning). What each NPU setting changes (first load, RAM, speed, accuracy): [NPU tuning](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-tuning).

<details>
<summary>Advanced tuning variables</summary>

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_PREFILL_CHUNK_SIZE` | NPU | Integer | `256`; `512` for a model with `GATED_DELTA_NET` (Qwen3.5, Qwen3.6) | Tokens in one NPU prefill step. Zero or less means the default. |
| `GGML_OPENVINO_KV_ONLY_PREFILL` | NPU | Boolean | `1` | KV-only prefill for Gemma 3n, Gemma 4 E2B and Gemma 4 E4B. `0` turns it off. |
| `GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT` | NPU | Enum | `q8_0_c`, `q4_0_128` for `Q3_K` | Layout of a `Q6_K` or `Q3_K` `token_embd.weight` on the NPU: `q8_0_c`, `f16`, `q4_0_128` or `q4_0_c`. |
| `GGML_OPENVINO_NPU_HOST_GATHER` | NPU | Boolean | `1` | Read the rows of embedding tables of 64 MiB or more on the host, from the GGUF data. `0` turns it off. |
| `GGML_OPENVINO_NPU_REQUANT_POLICY` | NPU | Enum | `group-128`, `int8` for `Q8_0` weights | Layout of quantized weights on the NPU: `group-128`, `channel-wise` or `int8`. See the notes. |
| `GGML_OPENVINO_ROPE_SINCOS` | all | Enum | `auto`: `host` on NPU, `device` on CPU and GPU | Where RoPE computes cos and sin: `auto`, `host`, `device` or `device_f32`. |
| `GGML_OPENVINO_GDN_DECOMPOSE` | NPU | Boolean | `1` on the Lunar Lake NPU, else `0` | Translate `GATED_DELTA_NET` (Qwen3.5) into MatMul operations. |
| `GGML_OPENVINO_MANUAL_GQA_ATTN` | all | Boolean | `1` on GPU, `0` on CPU and NPU | Build grouped-query attention from separate MatMul operations. |
| `GGML_OPENVINO_REQUANT_KQUANT` | CPU, GPU | Enum | unset | Select the requantized layout of quantized weights. See the notes. |
| `GGML_OPENVINO_EXACT_ZERO_POINT` | CPU, GPU | Boolean | `0` | Keep the exact zero point of asymmetric weights, not an integer one. Higher accuracy, lower speed. |
| `GGML_OPENVINO_ZP_CORRECTION` | GPU | Boolean | `0` | Keep the integer zero point of asymmetric weights and add its rounding error back with a small extra MatMul. Higher accuracy, lower speed, and faster than `GGML_OPENVINO_EXACT_ZERO_POINT`. |

Notes:

- `GGML_OPENVINO_PREFILL_CHUNK_SIZE`: a larger value can make long prompts faster. It also makes the first load longer.
- `GGML_OPENVINO_KV_ONLY_PREFILL`: the prefill graph only writes the KV cache, and one decode step computes the output token. The backend skips it for models with recurrent state. Details: [KV-only prefill](../../ggml/src/ggml-openvino/dev_doc/README.md#kv-only-prefill).
- `GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT`:
  - When set, it also applies to a `Q4_K` or `Q5_K` token embedding.
  - The 4-bit layouts use less memory and can lower accuracy.
  - `q4_0_128` gives `q4_0_c` when the row width is not a multiple of 128.
  - With `GGML_OPENVINO_NPU_HOST_GATHER` on, the backend does not convert a large table. Then only a tied output layer changes.
- `GGML_OPENVINO_NPU_HOST_GATHER`: the backend does not convert a table that it reads on the host, which lowers memory use. Details: [NPU host gather](../../ggml/src/ggml-openvino/dev_doc/README.md#npu-host-gather).
  - Lunar Lake NPU with NPU driver 1.39.1: with `0`, Gemma 4 E2B and Gemma 4 E4B fail to compile (`ZE_RESULT_ERROR_INVALID_ARGUMENT`). Keep the default (`1`).
- `GGML_OPENVINO_NPU_REQUANT_POLICY` values:
  - unset: `Q8_0` weights stay 8-bit (`Q8_0_C`). The other quantized weights use `group-128`.
  - `group-128`: every quantized weight 4-bit, `Q8_0` included (`Q4_0_128`, or `Q4_0_C` when the row width is not a multiple of 128). Faster decode for `Q8_0` weights, lower accuracy.
  - `channel-wise`: every quantized weight `Q4_0_C`. Lower accuracy than `group-128`.
  - `int8`: the quantized weights become 8-bit (`Q8_0_C`), `Q4_K` and `Q6_K` included. Higher accuracy, for example for `Q4_K_M` embedding models and small models (see [NPU weight precision](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-weight-precision)). Slower decode.
  - Exceptions that do not follow the value (`Q2_0` weights, the token embedding, the output weight, weights with fewer than 16 rows): [Weight layouts](../../ggml/src/ggml-openvino/dev_doc/README.md#weight-layouts).
  - Measurements and commands: [NPU weight precision](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-weight-precision).
- `GGML_OPENVINO_ROPE_SINCOS`: f16 angles lose accuracy at long positions.
  - `host`: f32 tables on the host. Static graphs (NPU) only, normal and NeoX RoPE only.
  - `device`: on the device.
  - `device_f32`: on the device, with the angle in f32. For long prompts on the GPU.
- `GGML_OPENVINO_REQUANT_KQUANT` values:
  - `q4_asym64`: `Q6_K` and `Q5_K` to `Q4_1_64` (4-bit, asymmetric, group size 64). It does not compile on the GPU. Use `q4_asym64_all` there.
  - `q4_asym64_all`: also converts `Q4_K`, `Q5_1`, `Q5_0`, `Q3_K` and the `Q8_0` MoE experts to `Q4_1_64`. The other `Q8_0` weights become `Q8_0_C` (8-bit): higher accuracy and slower decode than 4-bit weights. Rows whose width is not a multiple of 64 also use `Q8_0_C`. Recommended for Qwen3.6-35B-A3B `Q4_K_M`. See [Weight layouts](../../ggml/src/ggml-openvino/dev_doc/README.md#weight-layouts).
  - `native`: no requantization, except for the token embedding, the output weight and the MoE experts on the GPU. `IQ4_NL`, `IQ4_XS`, `IQ3_XXS` and `IQ3_S` weights stay exact as 8-bit values with one scale per 32 weights: more memory and slower decoding than the default `Q4_1_64`.
- `GGML_OPENVINO_EXACT_ZERO_POINT`: the asymmetric weights are `Q4_1`, `Q4_K`, `Q5_1`, and `Q5_K` with `native`. MoE expert weights that keep their GGUF layout always use the exact zero point. Requantized weights keep an integer zero point, for example the `Q4_1_64` MoE experts on the GPU (see [Weight layouts](../../ggml/src/ggml-openvino/dev_doc/README.md#weight-layouts)).
- `GGML_OPENVINO_ZP_CORRECTION`: the same asymmetric weights, dense ones only, where `MUL_MAT` reads the weight directly. A `GET_ROWS` of the weight (a tied token embedding) keeps the integer zero point. `GGML_OPENVINO_EXACT_ZERO_POINT=1` takes precedence.

</details>

### Deprecated

This variable is deprecated and will be removed.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_STATEFUL_EXECUTION` | CPU, GPU | Boolean | `0` | Keep the KV cache inside the OpenVINO model. Use the default, stateless execution (`0`). |

Details: [Deprecated: stateful execution](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md#deprecated-stateful-execution).

### Developer variables

Debug output, switches that turn a default optimization off, experimental options, memory options and older variable names are in [OpenVINO-ENV-VARS.md](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md).

## Known Limitations

### General

- The backend supports a subset of GGML ops: see the `OPENVINO` column of [docs/ops.md](../ops.md). An unsupported op, or an unsupported shape or case of an op, fails during OpenVINO translation.
  - To log the unsupported ops, see [Profiling and debug dumps](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#profiling-and-debug-dumps).
- Image input is experimental. Qwen3.5, Qwen3-VL and Gemma 4 E2B run on the CPU and the GPU with their matching projectors. On these devices, four-slot llama-server serving was validated with the unified and the split KV cache. For single-slot Gemma 4 E2B and Qwen3-VL 4B on the NPU, see [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input). Internals: [Multimodal](../../ggml/src/ggml-openvino/dev_doc/README.md#multimodal).
- Audio input is experimental. Gemma 4 E2B audio input runs on the CPU and the GPU, and needs a 32 GB system. See [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input).
- Qwen3-VL image input on the CPU needs a 32 GB system (peak about 14 GB of RAM).
- Mamba-based models (for example Falcon-H1): on CPU and GPU, the perplexity is slightly higher than with the ggml CPU backend.
- LoRA adapters in llama-server: the first request with a new adapter scale compiles the model again. The backend keeps the compiled models of the last four scales. On the CPU and the GPU, each one holds its own copy of the weights.
- Quantized KV cache (`-ctk` / `-ctv`) is experimental. `q8_0` and `q4_0` run on CPU and GPU with flash attention on (`-fa on`); not on the NPU. It saves memory at long contexts, but decode and prompt processing are slower than with `f16`, because the attended rows are converted to `f16` at each step. Use it when the KV cache does not fit in memory otherwise.
- `f32` and `bf16` KV cache (`-ctk` / `-ctv`) run on CPU and GPU; `bf16` does not run on the NPU. Prefer `f16` (the default): on the GPU, decode with `f32` or `bf16` is slower, and flash attention computes with `f16` K and V in all cases.

### GPU

- Qwen3-VL image input on a 16 GB system: the default `-ub 512` runs out of memory.
  - **Workaround:** `--image-max-tokens 256`. With `-ub 128` alone, a large image can still run out of memory. See [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input).
- Mamba-2 models (Falcon-H1, granite-4.0-h) in llama-server with a split KV cache (`-np N` without `--kv-unified`): the memory use grows with each request, until requests fail.
  - **Workaround:** keep the default number of slots, or add `--kv-unified`.
- Multiple GPUs (`GGML_OPENVINO_DEVICE=GPU.0,GPU.1` with `-sm layer`):
  - `-sm tensor` is slower than `-sm layer`. The GPUs run one after the other, and each layer is 2 graphs on each GPU.
  - Copies between GPUs go through RAM. There is no asynchronous copy and no peer-to-peer copy.
  - Only GPUs can be combined. A list with several NPUs, or with a GPU and the CPU or the NPU, is rejected.
- MoE models run in f16 only on the GPU, with or without the fused MoE op (`GGML_OPENVINO_MOE_OP`):
  - granitemoe models (for example `granite-3.1-1b-a400m`) can give wrong output (one repeated token) after a short prompt.
    - **Workaround:** `GGML_OPENVINO_MOE_OP=0`. The output is correct, but prompt processing is much slower. A file with `Q5_1` experts also needs `GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all`. See [MoE models on the GPU](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#moe-models-on-the-gpu).
  - `Q5_0` and `Q3_K` experts do not use the fused MoE op, so prompt processing is much slower.
    - **Workaround:** `GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all`, but not for granitemoe models. It converts the experts to 4 bits, which can lower the accuracy.
  - `GGML_OPENVINO_GPU_CONFIG="INFERENCE_PRECISION_HINT=f32"` fails to compile.
- A part of the model on the CPU (`--fit`, `--n-cpu-moe`, `--cpu-moe`, `-ngl`, `-ot`; see [Part of a model on the CPU](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#part-of-a-model-on-the-cpu)):
  - It is slower than the whole model on the GPU, most of all in prompt processing.
  - Gemma 3 and Gemma 4 with `-ngl N` are very slow, and gemma-3-4b can give an empty answer.
    - **Workaround:** keep all layers on the GPU, or use `GGML_OPENVINO_DEVICE=CPU`.
  - Models with recurrent layers (Qwen3.5, Qwen3.6, Nemotron 3) compile some parts again for each new prompt length. Each compile keeps one more copy of the weights of these parts on the GPU, so the GPU memory grows and can run out.
    - **Workaround:** for a MoE model, use `--cpu-moe`. The parts on the GPU are then small.
  - `-ot` rules that put the `ffn_up_exps` weights of a layer on the CPU and keep its `ffn_down_exps` weights on the GPU fail to compile. `--fit`, `--n-cpu-moe` and `--cpu-moe` do not make this split.
    - **Workaround:** put all experts of the layer on the CPU.
- With OpenVINO 2026.5, `GGML_OPENVINO_ENABLE_KV_4D=0` can stop a process that runs two models on the GPU at the same time (`CL_OUT_OF_RESOURCES`).
  - **Workaround:** keep the default (`1`). See [KV cache binding](../../ggml/src/ggml-openvino/dev_doc/README.md#kv-cache-binding).
- The GPU plugin computes some convolutions wrongly. On the GPU, the backend gives these ops to another backend: `CONV_TRANSPOSE_1D` and `CONV_TRANSPOSE_2D` with stride 1, and `CONV_2D` with a 1x1 f16 kernel and padding. A model with such an op does not run fully on OpenVINO, so cache-only mode does not work for it.

### NPU

- A large context can run out of memory or fail on the NPU. On the Lunar Lake NPU, decode also slows down sharply when the context is large; the size at which this starts depends on the model. The default context is the training context of the model (for example 131072 for Llama 3.2 1B). `-lv 4` shows the value in use, on the `llama_context: n_ctx` line.
  - **Workaround:** pass the smallest context that fits the use, for example `-c 512`, or `-c 256` for larger models. See [NPU context and prefill chunk](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-context-and-prefill-chunk).
- Image input was tested on Windows with OpenVINO 2026.5.1, Intel AI Boost NPU 5010, `llama-server -np 1 -c 4096`, the model's matching F16 projector and no disk cache. The first image and a new patch grid can take minutes to compile.
  - [Gemma 4 E2B](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#gemma-4-e2b-on-the-npu) with `Q4_0` weights.
  - [Qwen3-VL 4B Instruct](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#qwen3-vl-4b-on-the-npu) with `Q4_K_M` weights. On driver 32.0.201.14231, use the recipe's `NPU_DISABLE_IDLE_MEMORY_PRUNING=YES` setting for repeated image requests. The Gemma and Qwen projectors have the same file name but are not interchangeable.
- Other NPU image configurations and NPU audio input remain a work in progress. With Gemma 4 E2B, the answer can repeat or drop words.
  - **Workaround:** use the CPU or the GPU. See [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input).
- `llama-server -np N` with N greater than 1 needs the unified KV cache (`--kv-unified`). Without it, requests fail with `n_seq > 1 is not supported on NPU`. Without `-np`, llama-server uses 4 slots with the unified KV cache. See [llama-server](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#llama-server).
- `llama-perplexity` can give a wrong result unless `-ub` equals the prefill chunk size and `-b` is at most `-c`. For example, the default `-ub 512` is wrong at `-c 1024` and above, and `-ub 128` with a chunk size of 256 is wrong on some models.
  - **Workaround:** set `-b` to at most `-c`, so that each batch holds one sequence. Set `-ub` to the prefill chunk size (default 256, or 512 for a model with `GATED_DELTA_NET`).
  - MoE models such as Qwen3.6-35B-A3B: use a `-c` of at most twice `GGML_OPENVINO_PREFILL_CHUNK_SIZE` (for example `-c 256` with a chunk size of 128). The output rows of the last layer must not exceed the chunk size.
  - See [Perplexity](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#perplexity).
- `-fa off` fails on the NPU. Keep the default (`-fa auto`).
- The NPU runs the whole model. `-ngl N` with fewer layers than the model has fails. `--n-cpu-moe`, `--cpu-moe` and `--fit` can leave expert weights in the memory-mapped model file, but the NPU still runs these experts.
- Qwen3.5 and Qwen3.6 speculative decoding with MTP (`--spec-type draft-mtp`) fails on the NPU with `Compute error`.
  - **Workaround:** use the CPU or the GPU, or run without `--spec-type`. See [Speculative decoding](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#speculative-decoding).
- `Q4_K_M` embedding models lose accuracy on the NPU, where their weights become `Q4_0_128`: bge-m3 and nomic-embed-text `Q4_K_M` reach a cosine similarity of 0.93 and 0.84 with the ggml CPU backend (CPU and GPU: 0.96 and 0.98). The `Q8_0` files reach 0.997 or more.
  - **Workaround:** use a `Q8_0` file, or `GGML_OPENVINO_NPU_REQUANT_POLICY=int8` (0.997 and 0.994). See [Embeddings](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#embeddings).
- Embedding and reranking models without a KV cache (BERT-style models such as bge-m3, nomic-embed-text and the bge and jina rerankers, and embeddinggemma) compile again for each new input length on the NPU, and the compiled model cache does not store these graphs. Each new length adds a few seconds. Qwen3-Embedding and Qwen3-Reranker use the KV cache and do not compile again.
- Qwen3-Reranker: when several pairs in one `llama-embedding` call add up to more than one prefill chunk (256 tokens), the scores are wrong. The cause is the same as for the `llama-perplexity` limitation above: a batch with several sequences across prefill chunks. llama-server scores each pair alone and is correct.
  - **Workaround:** use llama-server (`--rerank`), or set `GGML_OPENVINO_PREFILL_CHUNK_SIZE` to at least the token count of all pairs together (for example `512`). See [Reranking](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#reranking).
- Gemma 4 E2B: the default decode graph is much less accurate than the prefill graph. `llama-perplexity -b 1 -ub 1`, which runs every token through the decode graph, gives a much higher perplexity than with the default batch sizes.
  - **Workaround:** `GGML_OPENVINO_NPU_CONFIG=NPUW_LLM_GENERATE_HINT=BEST_PERF`. See [NPU decode hint](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-decode-hint).
- Models that do not run on the NPU. They run on CPU and GPU.
  - Mamba-based models (for example Falcon-H1): the process stops with a floating-point exception (SIGFPE) during the NPU compilation.
  - `Ling-mini-2.0` (MoE with a sigmoid router): the compilation in the NPU driver fails with `Cannot create GatherMatmul layer ... from unsupported opset`.
- Lunar Lake NPU: `granite-4.0-1b` gives wrong output. The activations of the model exceed the FP16 range, and the NPU computes in FP16. The model runs correctly on CPU and GPU.

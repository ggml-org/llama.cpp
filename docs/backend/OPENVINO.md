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
- OpenVINO Runtime 2026.5 or later. See [Install OpenVINO Runtime](#install-openvino-runtime).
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

Install OpenVINO Runtime 2026.5.1 from an archive file: [Linux](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-linux.html) | [Windows](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-windows.html). The CI and the cookbook build scripts use this version.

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

- The first run of a model compiles it for the device, so the start takes longer. Set `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` to keep the compiled model for later starts: [compiled model cache](#compiled-model-cache).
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

The backend runs GGUF files with these weight types:

- `FP16`
- `BF16` (on Intel Xeon)
- `Q8_0`
- `Q4_0`
- `Q4_1`
- `Q4_K`
- `Q5_0`
- `Q5_1`
- `Q5_K`
- `Q6_K`
- `Q2_0`
- `Q3_K`
- `IQ4_NL`
- `IQ4_XS`
- `IQ3_XXS`
- `IQ3_S`

`Q4_K_M` files mix `Q4_K` tensors with `Q6_K` tensors, and sometimes `Q5_K` or `Q8_0` tensors (for example Qwen3.5).

How each device stores quantized weights:

- CPU and GPU: by default, `Q2_0`, `Q4_0`, `Q4_1`, `Q4_K` and `Q8_0` weights keep their GGUF layout. On the GPU with OpenVINO 2026.x, `Q2_0` weights become 4-bit, except ternary weights with a group size of 128. `Q3_K` weights keep their values, with one scale per 16 weights. `Q5_0`, `Q5_1`, `Q5_K` and `Q6_K` weights become 8-bit. `IQ4_NL`, `IQ4_XS`, `IQ3_XXS` and `IQ3_S` weights become 4-bit (`Q4_1_64`). `GGML_OPENVINO_REQUANT_KQUANT` can select other layouts.
- NPU: `Q2_0` weights stay 2-bit and `Q8_0` weights stay 8-bit (`Q8_0_C`). The other quantized weights become 4-bit (`Q4_0_128`, or `Q4_0_C`). `GGML_OPENVINO_NPU_REQUANT_POLICY` changes this, see [Advanced tuning](#advanced-tuning).

Exceptions (token embedding, output weight, GPU MoE experts, NPU host gather) and the layout names: [Weight layouts](../../ggml/src/ggml-openvino/dev_doc/README.md#weight-layouts).

## Supported llama.cpp Tools

The OpenVINO backend works with the standard llama.cpp tools below. Tool coverage differs between CPU, GPU and NPU. See [Known Limitations](#known-limitations).

- llama-bench
- llama-cli
- llama-completion
- llama-embedding
- llama-mtmd-cli (image input on CPU and GPU, experimental)
- llama-perplexity
- llama-server
- llama-simple

## Validated Models

The table shows the test status of each model on each device. The backend is expected to work on more [devices](#supported-devices), [model precisions](#supported-model-precisions), [llama.cpp tools](#supported-llamacpp-tools) and model architectures.

**Legend and test configuration:**
- **Status:** ✓ = Passed | ~ = Accuracy issues | ✗ = Failed or Unsupported
- **Test:** `llama-cli` with `Q4_K_M` files. The embedding models run with `llama-embedding` and `Q8_0` files, and pass at a cosine similarity of at least 0.99 with the ggml CPU backend. The reranking models run with `llama-embedding --pooling rank` and `llama-server --rerank`, and pass when the scores rank the documents as the ggml CPU backend does.
- **Vision models:** each cell shows the status with text input. Image input fails on the NPU, see [Known Limitations](#known-limitations).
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
- `NPUW_LLM_GENERATE_HINT` in `GGML_OPENVINO_NPU_CONFIG` changes only the NPU decode graph, as in the NPUW LLM pipeline of OpenVINO. `BEST_PERF` compiles the decode graph as one NPUW subgraph (`NPUW_ONLINE_PIPELINE=NONE`), which makes the first compilation longer. See [NPU decode hint](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-decode-hint).
- Exceptions with `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`: the backend removes `CACHE_DIR`. On the CPU and the GPU, it also sets `CACHE_MODE=OPTIMIZE_SPEED`. On the NPU, it also removes `CACHE_MODE` and sets `NPUW_WEIGHTS_BANK`.
- OpenVINO checks the properties when the model loads. If it rejects one, the load fails and the error names the variable.
- `NPU_COMPILER_TYPE` selects the NPU compiler. The backend default is `DRIVER`. Qwen3.5 models (`GATED_DELTA_NET` layers) compile with `PLUGIN` unless `NPU_COMPILER_TYPE` is set. Values: [NPU plugin properties](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md#npu-plugin-properties).
- The properties that the backend sets: [NPU](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md#npu-plugin-properties), [GPU and CPU](../../ggml/src/ggml-openvino/dev_doc/OpenVINO-ENV-VARS.md#gpu-and-cpu-plugin-properties).
- All properties and their values: [NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html), [GPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html), [CPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html).

### Compiled model cache

The cache keeps compiled models on disk, so later starts of the same model load faster. `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` (see [Basic](#basic)) turns it on. Use the same model and the same settings in every run.

- Recipes: [Compiled model cache](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#compiled-model-cache).
- Internals and restrictions: [Compiled model cache](../../ggml/src/ggml-openvino/dev_doc/README.md#compiled-model-cache).

These variables change how the backend uses the cache:

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY` | CPU, GPU | Boolean | `0` | Require the cached model and skip the weight upload and the compilation. |
| `GGML_OPENVINO_SELF_CONTAINED_MMAP` | NPU | Boolean | `0` | Later runs only. Use the memory-mapped GGUF file as the model buffer, for a lower RAM peak. |
| `GGML_OPENVINO_CACHE_DIR` | all | String | unset | Directory for the cache of the OpenVINO plugin itself. |

Notes:

- `GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY` needs mmap loading and a model that runs fully on OpenVINO. It does not work for MoE models on the CPU.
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
- `GGML_OPENVINO_NPU_REQUANT_POLICY` values:
  - unset: `Q8_0` weights stay 8-bit (`Q8_0_C`). The other quantized weights use `group-128`.
  - `group-128`: every quantized weight 4-bit, `Q8_0` included (`Q4_0_128`, or `Q4_0_C` when the row width is not a multiple of 128). Faster decode for `Q8_0` weights, lower accuracy.
  - `channel-wise`: every quantized weight `Q4_0_C`. Lower accuracy than `group-128`.
  - `int8`: the quantized weights become 8-bit (`Q8_0_C`), `Q4_K` and `Q6_K` included. Higher accuracy, for example for `Q4_K_M` embedding models and small models (see [NPU weight precision](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-weight-precision)). Slower decode.
  - `Q2_0` weights, the token embedding and the output weight keep their own layouts, and weights with fewer than 16 rows (the classifier head of a reranking model) become `F16`, whatever the value. See [Weight layouts](../../ggml/src/ggml-openvino/dev_doc/README.md#weight-layouts).
  - Measurements and commands: [NPU weight precision](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-weight-precision).
- `GGML_OPENVINO_ROPE_SINCOS`: f16 angles lose accuracy at long positions.
  - `host`: f32 tables on the host. Static graphs (NPU) only, normal and NeoX RoPE only.
  - `device`: on the device.
  - `device_f32`: on the device, with the angle in f32. For long prompts on the GPU.
- `GGML_OPENVINO_REQUANT_KQUANT` values:
  - `q4_asym64`: `Q6_K` and `Q5_K` to `Q4_1_64` (4-bit, asymmetric, group size 64).
  - `q4_asym64_all`: also `Q4_K`, `Q8_0`, `Q5_1`, `Q5_0` and `Q3_K`.
  - `q4_sym128`: `Q6_K` and `Q5_K` to `Q4_0_128` (4-bit, symmetric, group size 128).
  - `q4_sym128_all`: also `Q4_K`, `Q3_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS` and `IQ3_S`.
  - `native`: no requantization. `IQ4_NL`, `IQ4_XS`, `IQ3_XXS` and `IQ3_S` weights stay exact as 8-bit values with one scale per 32 weights: more memory and slower decoding than the default `Q4_1_64`.
- `q4_asym64_all` in detail (recommended for Qwen3.6-35B-A3B `Q4_K_M`):
  - It converts `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_1`, `Q5_0` and `Q3_K` weights to asymmetric INT4 with group size 64. This includes the dense `Q8_0` projections.
  - `token_embd.weight` and `output.weight` keep symmetric channel-wise INT8. On the GPU, `Q5_0`, `Q5_1` and `Q8_0` tables keep their layout. `Q2_0` tables stay 2-bit.
  - `Q8_0`, `Q5_1` and `Q5_0` rows whose width is not a multiple of 64 also use channel-wise INT8.
  - For these source types, it follows the primary and backup precision scheme of [NNCF](https://github.com/openvinotoolkit/nncf) `INT4_ASYM` with `ratio=1.0`, `group_size=64` and `backup_mode=INT8_SYM`.
  - It requantizes the GGUF values, not the original floating-point model. Floating-point weights stay unchanged.
- `GGML_OPENVINO_EXACT_ZERO_POINT`: the asymmetric weights are `Q4_1`, `Q4_K`, `Q5_1`, and `Q5_K` with `native`. MoE expert weights always use the exact zero point.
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

- The backend supports a subset of GGML ops. An unsupported op, or an unsupported shape or case of an op, fails during OpenVINO translation.
  - To log the unsupported ops, see [Profiling and debug dumps](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#profiling-and-debug-dumps).
- Image input is experimental. Qwen3.5, Qwen3-VL and Gemma 4 E2B image input runs on the CPU and the GPU, with the matching projector of each model. Four-slot llama-server serving was validated with the unified and the split KV cache. See [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input). Internals: [Multimodal](../../ggml/src/ggml-openvino/dev_doc/README.md#multimodal).
- Audio input is a work in progress. Gemma 4 audio input is not enabled. Its preprocessing and Conformer graphs still need dynamic length and block handling, runtime padding, view and state offsets, and compiled-model reuse across input lengths.
- Qwen3-VL image input on the CPU needs a 32 GB system (peak about 14 GB of RAM).
- Mamba-based models (for example Falcon-H1): on CPU and GPU, the perplexity is slightly higher than with the ggml CPU backend.
- Quantized KV cache (`-ctk` / `-ctv`) is experimental. `q8_0` and `q4_0` run on CPU and GPU with flash attention on (`-fa on`); not on the NPU. It saves memory at long contexts, but decode and prompt processing are slower than with `f16`, because the attended rows are converted to `f16` at each step. Use it when the KV cache does not fit in memory otherwise.

### GPU

- Qwen3-VL image input on a 16 GB system: the default `-ub 512` runs out of memory.
  - **Workaround:** `--image-max-tokens 256`. With `-ub 128` alone, a large image can still run out of memory. See [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input).
- Muse-Glimmer-30B with a DFlash draft needs a 64 GB system (peak about 45 GB of RAM). See [Muse-Glimmer-30B](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#muse-glimmer-30b-with-a-dflash-draft-on-the-gpu).
- Multiple GPUs (`GGML_OPENVINO_DEVICE=GPU.0,GPU.1` with `-sm layer`):
  - `-sm tensor` is slower than `-sm layer`. The GPUs run one after the other, and each layer is 2 graphs on each GPU.
  - Copies between GPUs go through RAM. There is no asynchronous copy and no peer-to-peer copy.
  - Only GPUs can be combined. A list with several NPUs, or with a GPU and the CPU or the NPU, is rejected.
- MoE models run in f16 only on the GPU, with or without the fused MoE op (`GGML_OPENVINO_MOE_OP`):
  - granitemoe models (for example `granite-3.1-1b-a400m`) can give wrong output (one repeated token) after a short prompt.
    - **Workaround:** `GGML_OPENVINO_MOE_OP=0`. The output is correct, but prompt processing is much slower. See [MoE models on the GPU](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#moe-models-on-the-gpu).
  - `GGML_OPENVINO_GPU_CONFIG="INFERENCE_PRECISION_HINT=f32"` fails to compile.
- `llama-perplexity` with MoE models needs one sequence in each batch.
  - **Workaround:** set `-b` to the `-c` value. See [Perplexity](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#perplexity).
- With OpenVINO 2026.5, `GGML_OPENVINO_ENABLE_KV_4D=0` can stop a process that runs two models on the GPU at the same time (`CL_OUT_OF_RESOURCES`).
  - **Workaround:** keep `GGML_OPENVINO_ENABLE_KV_4D` unset. It is then on with OpenVINO 2026.5 or later. See [KV cache binding](../../ggml/src/ggml-openvino/dev_doc/README.md#kv-cache-binding).
- Qwen MTP serving in cache-only mode (`GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1`) needs OpenVINO 2026.5.1 or later, which has the dynamic output-binding fix [openvino#39354](https://github.com/openvinotoolkit/openvino/pull/39354).
  - Imported MTP graphs need the fix even though the backend removes the recurrent cache Results. See [Speculative decoding](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#speculative-decoding).

### NPU

- The default context is the training context of the model (for example 131072 for Llama 3.2 1B). On the NPU, this can run out of memory, fail or lower performance. `-lv 4` shows the value in use, on the `llama_context: n_ctx` line.
  - **Workaround:** pass `-c <N>`, for example `-c 512`. See [NPU context and prefill chunk](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-context-and-prefill-chunk).
- Image input fails on the NPU because of dynamic shapes. NPU image input, also for Qwen3-VL, is a work in progress.
  - **Workaround:** use the CPU or the GPU. See [Image input](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#image-input).
- `llama-server -np N` with N greater than 1 needs the unified KV cache (`--kv-unified`). Without it, requests fail with `n_seq > 1 is not supported on NPU`. Without `-np`, llama-server uses 4 slots with the unified KV cache. See [llama-server](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#llama-server).
- `llama-perplexity` can give a wrong result unless `-ub` equals the prefill chunk size and `-b` is at most `-c`. For example, the default `-ub 512` is wrong at `-c 1024` and above, and `-ub 128` with a chunk size of 256 is wrong on some models.
  - **Workaround:** set `-b` to at most `-c`, so that each batch holds one sequence. Set `-ub` to the prefill chunk size (default 256, or 512 for a model with `GATED_DELTA_NET`).
  - MoE models such as Qwen3.6-35B-A3B: use a `-c` of at most twice `GGML_OPENVINO_PREFILL_CHUNK_SIZE` (for example `-c 256` with a chunk size of 128). The output rows of the last layer must not exceed the chunk size.
  - See [Perplexity](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#perplexity).
- Flash attention must stay on, which is the default (`-fa auto`). With `-fa off`, the run fails on the NPU. llama-server with the unified KV cache turns flash attention off by itself, and that case runs.
- `Q8_0` weights stay 8-bit on the NPU. Compared with 4-bit weights, decode is slower, prompt processing is faster, and the perplexity is closer to the CPU. This also applies to the `Q8_0` tensors of some `Q4_K_M` files (for example Qwen3.5). The NPU weight layout is part of the compiled model cache key, so a change of `GGML_OPENVINO_NPU_REQUANT_POLICY` compiles each NPU model again.
  - **Workaround:** for faster decode, `GGML_OPENVINO_NPU_REQUANT_POLICY=group-128`. See [NPU weight precision](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-weight-precision).
- `Q4_K_M` embedding models lose accuracy on the NPU, where their weights become `Q4_0_128`: bge-m3 and nomic-embed-text `Q4_K_M` reach a cosine similarity of 0.93 and 0.84 with the ggml CPU backend (CPU and GPU: 0.96 and 0.98). The `Q8_0` files reach 0.997 or more.
  - **Workaround:** use a `Q8_0` file, or `GGML_OPENVINO_NPU_REQUANT_POLICY=int8` (0.997 and 0.994). See [Embeddings](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#embeddings).
- Embedding and reranking models without a KV cache (BERT-style models such as bge-m3, nomic-embed-text and the bge and jina rerankers, and embeddinggemma) compile again for each new input length on the NPU, and the compiled model cache does not store these graphs. Each new length adds a few seconds. Qwen3-Embedding and Qwen3-Reranker use the KV cache and do not compile again.
- Qwen3-Reranker: when several pairs in one `llama-embedding` call add up to more than one prefill chunk (256 tokens), the scores are wrong. The cause is the same as for the `llama-perplexity` limitation above: a batch with several sequences across prefill chunks. llama-server scores each pair alone and is correct.
  - **Workaround:** use llama-server (`--rerank`), or set `GGML_OPENVINO_PREFILL_CHUNK_SIZE` to at least the token count of all pairs together (for example `512`). See [Reranking](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#reranking).
- Mamba-based models (for example Falcon-H1) do not run on the NPU. The process stops with a floating-point exception (SIGFPE) during the NPU compilation. The models run on CPU and GPU.
- `Ling-mini-2.0` (MoE with a sigmoid router) does not run on the NPU. The compilation in the NPU driver fails with `Cannot create GatherMatmul layer ... from unsupported opset`. The model runs on CPU and GPU.
- MoE models with a softmax router and SwiGLU experts (for example Qwen3.6-35B-A3B) run on the NPU through the MoE support of NPUW. A 35B MoE model needs nearly all of a 32 GB system.
  - **Workaround:** use a small context and the settings in [Qwen3.6-35B-A3B on the NPU](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#qwen36-35b-a3b-on-the-npu).
- The first load of a model on the NPU compiles it for the device. This can take minutes for large models.
  - **Workaround:** set `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`. See [Compiled model cache](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#compiled-model-cache).
- With `GGML_OPENVINO_KV_SLICE=0`, `llama-bench -d` fails on the NPU.
  - **Workaround:** keep the default (`1`). See [KV cache binding](../../ggml/src/ggml-openvino/dev_doc/README.md#kv-cache-binding).
- Gemma 4 E2B: the default decode graph is much less accurate than the prefill graph. `llama-perplexity -b 1 -ub 1`, which runs every token through the decode graph, gives a much higher perplexity than with the default batch sizes.
  - **Workaround:** `GGML_OPENVINO_NPU_CONFIG=NPUW_LLM_GENERATE_HINT=BEST_PERF`. See [NPU decode hint](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-decode-hint).
- Lunar Lake NPU: decode slows down sharply when the context is large. The context size at which this starts depends on the model.
  - **Workaround:** pass the smallest context that fits the use, for example `-c 512`, or `-c 256` for larger models. See [NPU context and prefill chunk](../../ggml/src/ggml-openvino/dev_doc/COOKBOOK.md#npu-context-and-prefill-chunk).
- Lunar Lake NPU: `granite-4.0-1b` gives wrong output. The activations of the model exceed the FP16 range, and the NPU computes in FP16. The model runs correctly on CPU and GPU.
- Lunar Lake NPU with NPU driver 1.39.1: with `GGML_OPENVINO_NPU_HOST_GATHER=0`, Gemma 4 E2B and Gemma 4 E4B fail to compile (`ZE_RESULT_ERROR_INVALID_ARGUMENT`).
  - **Workaround:** keep the default (`1`).

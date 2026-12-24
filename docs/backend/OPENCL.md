# llama.cpp for OpenCL

- [llama.cpp for OpenCL](#llamacpp-for-opencl)
  - [Background](#background)
    - [Llama.cpp + OpenCL](#llamacpp--opencl)
  - [OS](#os)
  - [Hardware](#hardware)
    - [Adreno GPU](#adreno-gpu)
  - [DataType Supports](#datatype-supports)
  - [Quick Start](#quick-start)
  - [Model Preparation](#model-preparation)
  - [Tested Models](#tested-models)
  - [Performance Tips](#performance-tips)
    - [Speculative Decoding](#speculative-decoding)
    - [Recommended Settings](#recommended-settings)
  - [Binary Kernel Library](#binary-kernel-library)
  - [CMake Options](#cmake-options)
  - [Runtime Environment Variables](#runtime-environment-variables)
  - [Android](#android)
    - [I. Setup Environment](#i-setup-environment)
    - [II. Build llama.cpp](#ii-build-llamacpp)
  - [Windows 11 Arm64](#windows-11-arm64)
    - [I. Setup Environment](#i-setup-environment-1)
    - [II. Build llama.cpp](#ii-build-llamacpp-1)
  - [Linux](#linux)
    - [I. Setup Environment](#i-setup-environment-2)
    - [II. Build llama.cpp](#ii-build-llamacpp-2)
  - [Known Issues](#known-issues)
  - [TODO](#todo)

## Background

OpenCL (Open Computing Language) is an open, royalty-free standard for cross-platform, parallel programming of diverse accelerators found in supercomputers, cloud servers, personal computers, mobile devices and embedded platforms. OpenCL specifies a programming language (based on C99) for programming these devices and application programming interfaces (APIs) to control the platform and execute programs on the compute devices. Similar to CUDA, OpenCL has been widely used to program GPUs and is supported by most GPU vendors.

### Llama.cpp + OpenCL

The llama.cpp OpenCL backend is designed to enable llama.cpp on **Qualcomm Adreno GPU** firstly via OpenCL. Thanks to the portabilty of OpenCL, the OpenCL backend can also run on certain Intel GPUs such as those that do not have [SYCL](/docs/backend/SYCL.md) support although the performance is not optimal.

## OS

| OS      | Status  | Verified                                                                                           |
|---------|---------|----------------------------------------------------------------------------------------------------|
| Android | Support | Snapdragon 8 Gen 3, Snapdragon 8 Elite, Snapdragon 8 Elite Gen 5, Snapdragon 8 Elite Extreme Gen 6 |
| Windows | Support | Windows 11 Arm64 with Snapdragon X Elite, Snapdragon X2 Elite                                      |
| Linux   | Support | Ubuntu 22.04 WSL2 with Intel 12700H; Dragonwing IQ-8275, IQ-9075, IQ-10                            |

## Hardware

### Adreno GPU

**Verified devices**

<table>
  <tr><th>Generation</th><th>Adreno GPU</th><th>Status</th></tr>
  <tr><td rowspan="4" align="center" valign="middle">A6x</td><td>Adreno 619 (Snapdragon 695)</td><td align="center">Partial [1]</td></tr>
  <tr><td>Adreno 642L (Snapdragon 778G)</td><td align="center">Partial [2]</td></tr>
  <tr><td>Adreno 623 (Dragonwing IQ-8275)</td><td align="center">Support</td></tr>
  <tr><td>Adreno 663 (Dragonwing IQ-9075)</td><td align="center">Support</td></tr>
  <tr><td rowspan="4" align="center" valign="middle">A7x</td><td>Adreno 730 (Snapdragon 8+ Gen 1)</td><td align="center">Expected [3]</td></tr>
  <tr><td>Adreno 740 (Snapdragon 8 Gen 2)</td><td align="center">Support</td></tr>
  <tr><td>Adreno 750 (Snapdragon 8 Gen 3)</td><td align="center">Support</td></tr>
  <tr><td>Adreno 735 + 753 (Dragonwing IQ-10)</td><td align="center">Support</td></tr>
  <tr><td rowspan="4" align="center" valign="middle">A8x</td><td>Adreno 810 (Snapdragon 7s Gen 3)</td><td align="center">Support</td></tr>
  <tr><td>Adreno 830 (Snapdragon 8 Elite)</td><td align="center">Support</td></tr>
  <tr><td>Adreno 840 (Snapdragon 8 Elite Gen 5)</td><td align="center">Support</td></tr>
  <tr><td>Adreno 850 (Snapdragon 8 Elite Extreme Gen 6)</td><td align="center">Support</td></tr>
  <tr><td rowspan="2" align="center" valign="middle">X1 (Windows on Snapdragon)</td><td>Adreno X1-45 (Snapdragon X Plus)</td><td align="center">Support</td></tr>
  <tr><td>Adreno X1-85 (Snapdragon X Elite)</td><td align="center">Support</td></tr>
  <tr><td rowspan="3" align="center" valign="middle">X2 (Windows on Snapdragon)</td><td>Adreno X2-45 (Snapdragon X2 Plus)</td><td align="center">Support</td></tr>
  <tr><td>Adreno X2-85 (Snapdragon X2 Elite)</td><td align="center">Support</td></tr>
  <tr><td>Adreno X2-90 (Snapdragon X2 Elite)</td><td align="center">Support</td></tr>
</table>

[1] OpenCL 2.0 device: build with `-DGGML_OPENCL_TARGET_VERSION=200`. Models run and give the same output as the CPU. Prompt processing is faster than on the CPU, but token generation is slower, and two small-batch `MUL_MAT` cases fail in `test-backend-ops`.

[2] OpenCL 2.0 device: build with `-DGGML_OPENCL_TARGET_VERSION=200`. The backend starts, but its compiler (E031.38) cannot build some of the kernel programs yet; support is in progress.

[3] Not tested; same generation as the Adreno 740 and 750.

> A6x GPUs with a recent driver and compiler are supported; they are usually found in IoT platforms.
However, A6x GPUs in phones are likely not supported due to the outdated driver and compiler.
Drivers that support only OpenCL 2.0 need a build with `-DGGML_OPENCL_TARGET_VERSION=200`.

## DataType Supports

| DataType                       | Dense (`MUL_MAT`) | MoE (`MUL_MAT_ID`) |
|:------------------------------:|:-----------------:|:------------------:|
| F32, F16, BF16                 | Support           | Support            |
| Q1_0, Q2_0                     | Support           | -                  |
| Q4_0, Q8_0, MXFP4              | Support           | Support            |
| Q4_1, Q5_0, Q5_1               | Support           | A8x, X1, X2 [1]    |
| Q2_K, Q3_K                     | Support           | -                  |
| Q4_K, Q5_K, Q6_K               | Support           | A8x, X1, X2 [1]    |
| IQ1_S, IQ4_NL                  | Support           | -                  |
| IQ1_M, IQ4_XS                  | Support           | Support            |
| IQ2_XXS, IQ2_XS, IQ2_S         | Support           | Support [2]        |
| IQ3_XXS, IQ3_S                 | Support           | Support [2]        |

[1] Adreno A8x (810, 830, 840, 850), X1 and X2 GPUs, with the Adreno kernels (`GGML_OPENCL_USE_ADRENO_KERNELS=ON`, the default). On Adreno 6xx and 7xx GPUs, MoE layers of these types run on the CPU.

[2] Needs the Adreno kernels (`GGML_OPENCL_USE_ADRENO_KERNELS=ON`, the default).

An operation that the backend does not support runs on the CPU.

`MUL_MAT` supports F32 weight scales per tensor or per output channel. `MUL_MAT_ID` supports F32 weight scales per tensor, per expert, or per output channel of each expert.

`MUL_MAT_ID` accepts an expert id of `-1` and writes zeros to that slot. `ADD_ID` adds no bias for `-1`, including in fused MoE operations.

## Quick Start

On Windows 11 Arm64 with a Snapdragon X or X2, a prebuilt build is available from the [releases page](https://github.com/ggml-org/llama.cpp/releases):

- `llama-<tag>-bin-win-opencl-adreno-arm64.zip` contains the OpenCL backend.
- `llama-<tag>-bin-win-vulkan-arm64.zip` contains both the OpenCL and the Vulkan backends. The Adreno GPU runs on OpenCL and other GPUs run on Vulkan. `winget install llama.cpp` installs this zip on Arm64.

The release zips do not include the [binary kernel library](#binary-kernel-library). Copy `adreno-opencl-kernels.dll` next to the executables for faster prompt processing.

On Android and Linux, build from source as described in [Android](#android) and [Linux](#linux).

To check that the GPU is used, run with `-ngl 99` and look for these lines in the log:

```text
ggml_opencl: device: 'QUALCOMM Adreno(TM) ...'
ggml_opencl: loaded bin kernel library adreno-opencl-kernels.dll
load_tensors: offloaded 37/37 layers to GPU
```

The second line is printed only when the binary kernel library is found; it is `libadreno-opencl-kernels.so` on Android. `llama-cli --list-devices` lists the OpenCL device as `GPUOpenCL`.

## Model Preparation

Download GGUF models directly from Hugging Face; all common quantizations are supported.

Some guidance on choosing a quantization for Adreno:

- `Q4_0` has the most optimized kernels and is usually the fastest for both prompt processing and token generation.
- `Q4_K_M` is well supported and gives better quality per bit. Token generation is usually a little slower than `Q4_0`.
- `Q8_0` is a good choice for small draft models in speculative decoding.
- For MoE models, `Q4_0`, `Q8_0` and `MXFP4` experts run on the GPU on every supported Adreno. K-quant experts run on the GPU only on A8x, X1 and X2; on Adreno 6xx and 7xx they run on the CPU (see [DataType Supports](#datatype-supports)).
- To requantize a model so that all weights use `Q4_0`, use `llama-quantize --pure model-f16.gguf model-q4_0-pure.gguf Q4_0`.

## Tested Models

The following models have been run with the OpenCL backend, with the quantizations listed.
Other models of the same architectures are expected to work.

| Family          | Models                                                  | Quantizations                | Snapdragon X (X1, X2) | Snapdragon 8 (840, 850) |
|:----------------|:--------------------------------------------------------|:-----------------------------|:---------------------:|:-----------------------:|
| Llama           | Llama 3.2 1B, 3B                                        | Q4_0, Q4_K_M, Q8_0           | Yes                   | Yes                     |
| Qwen            | Qwen3 4B, Qwen3 30B-A3B (MoE)                           | Q4_0, Q4_K_M, Q8_0           | Yes                   | Yes                     |
| Qwen            | Qwen3.5 4B, Qwen3.5 / Qwen3.6 35B-A3B (MoE)             | Q4_0, Q4_K_M, MXFP4          | Yes                   | Yes                     |
| Qwen            | Qwen4 35B-A3B (MoE)                                     | Q4_0, Q4_K_M                 | Yes                   | Yes                     |
| Gemma           | Gemma 4 E4B, 12B, 26B-A4B (MoE), 31B                    | Q4_0, Q4_K_M, Q8_0           | Yes                   | Yes                     |
| gpt-oss         | gpt-oss 20B (MoE)                                       | MXFP4                        | Yes                   | Yes                     |
| NVIDIA Nemotron | Nemotron 3.5 Lightning 30B-A3B (hybrid Mamba MoE)       | Q4_0, MXFP4                  | Yes                   | -                       |
| Granite         | Granite 3.0 1B-A400M, 3B-A800M (MoE)                    | Q4_0, Q4_K_M, Q8_0           | Yes                   | Yes                     |
| Meta Muse       | Muse Glimmer 30B                                        | Q4_K_M                       | Yes                   | -                       |
| Phi             | Phi-3.5 mini                                            | Q4_0, Q8_0                   | -                     | Yes                     |

Larger models need a device with enough memory; for example, a 30B MoE model at 4 bits needs about 18 GB.

## Performance Tips

- **Offload all layers.** Use `-ngl 99`. A partial offload runs the remaining layers on the CPU and is much slower.
- **Use the binary kernel library** on the GPUs it targets (see [Binary Kernel Library](#binary-kernel-library)). It mainly speeds up prompt processing.
- **Expect a slower first run.** OpenCL kernels are compiled the first time and cached on disk (see [Program Binary Cache](#program-binary-cache)). Later runs start faster. Discard the first run when benchmarking.
- **Flash attention.** `-fa auto` (the default) is a reasonable start. Whether `-fa on` or `-fa off` is faster depends on the model and the context length, so measure both with `llama-bench -fa 0,1`. With flash attention, an F16 KV cache (the default) uses the fastest kernels.
- **Batch size.** The best `-ub` depends on the model. Dense models are usually fastest at the default 512. Some MoE models process short prompts faster with `-ub 1024` or `2048`, but the gain shrinks or reverses with a deep KV cache. Measure at the context depth you use, for example `llama-bench -ub 512,1024,2048 -d 0,16384`. The output buffer needs `ub x n_vocab x 4` bytes in one allocation; keep it below the `max mem alloc size` printed at startup.
- **Long context.** Use `-fa on` for long contexts. Without flash attention, the attention buffers grow with the context and can exceed the per-allocation limit, so the context fails to create.
- **Speculative decoding.** See [Speculative Decoding](#speculative-decoding).
- **CPU threads.** Most of the work runs on the GPU. The CPU threads (`-t`) matter for the operations that still run on the CPU; on phones, using the big cores only is often faster than using all cores.
- **Device state.** Phones throttle under sustained load and when on battery. For repeatable numbers, benchmark on a cool device connected to power, and repeat runs (`llama-bench -r 5`).

### Speculative Decoding

Token generation on Adreno is limited by memory bandwidth: each token reads all the weights once.
Verifying several drafted tokens in one batch reads the weights once too, so speculative decoding can raise token generation substantially.

- **Dense target models benefit the most.** Verifying 8 tokens costs about the same as generating 1.
- **For MoE target models, measure first.** Different tokens use different experts, so the verify cost grows with the number of drafted tokens. A drafter that is large relative to the active weights per token, or a long context, can make speculative decoding slower than plain decoding.
- **Drafter.** Use the model's MTP head when it has one (`--spec-type draft-mtp`, with the MTP GGUF passed as `-md` if it ships separately), or a small model of the same family (`-md`). Offload it too (`-ngld 99`). Try both Q4_0 and Q8_0 drafters.
- **Draft length.** `--spec-draft-n-max 6` or `7`. The backend has kernels for verify batches of up to 8 tokens; longer drafts use the prompt-processing kernels and are slower.
- **Acceptance threshold.** Start with `--spec-draft-p-min 0`. For small target models, where a drafted token costs relatively more, a higher threshold such as `0.5` can be faster.
- **Flash attention.** With speculative decoding, `-fa off` was faster on the gemma-4 models we measured, even where `-fa on` is faster without it, at contexts up to 8k. For long contexts, see the long context tip above.

On the X2-90, MTP speculative decoding makes token generation about 3x faster for gemma-4-31B and about 1.5x faster for gemma-4-E4B:

```sh
# gemma-4-31B, QAT Q4_0 with the QAT Q4_0 MTP drafter
llama-server -m gemma-4-31B-it-qat-Q4_0.gguf -md mtp-gemma-4-31B-it-Q4_0.gguf --spec-type draft-mtp \
  --spec-draft-n-max 6 --spec-draft-p-min 0 -ngl 99 -ngld 99 -fa off

# gemma-4-E4B, Q4_K_M with the Q8_0 MTP drafter
llama-server -m gemma-4-E4B-it-Q4_K_M.gguf -md mtp-gemma-4-E4B-it-Q8_0.gguf --spec-type draft-mtp \
  --spec-draft-n-max 7 --spec-draft-p-min 0.5 -ngl 99 -ngld 99 -fa off
```

### Recommended Settings

Starting points for some models; measure on your device and workload.

| Model                                    | Settings                                                                                                    |
|:-----------------------------------------|:------------------------------------------------------------------------------------------------------------|
| gemma-4-31B                              | QAT Q4_0. MTP drafter, `--spec-draft-n-max 6 --spec-draft-p-min 0 -fa off`.                                 |
| gemma-4-12B                              | QAT Q4_0. MTP drafter, `--spec-draft-n-max 6 --spec-draft-p-min 0 -fa off`.                                 |
| gemma-4-E4B                              | Q4_K_M or Q4_0. MTP drafter, `--spec-draft-n-max 7 --spec-draft-p-min 0.5 -fa off`.                         |
| gemma-4-26B-A4B (MoE)                    | QAT Q4_0. MTP helps only short prompts; run without it for long prompts.                                    |
| Qwen3.5-35B-A3B (MoE)                    | Q4_0 or Q4_K_M. The built-in MTP head works but does not pay; run without it. `-ub 1024` for short prompts. |
| Nemotron 3.5 Lightning 30B-A3B (MoE)     | `-fa on`; `-ub 2048` up to about 16k of context. Its MTP head is too large to pay.                          |
| gpt-oss-20b (MoE)                        | MXFP4. `-fa on`, required past about 16k of context.                                                        |
| Small dense models (Llama 3.2, Qwen3 4B) | Q4_0 for speed, Q4_K_M for quality. Default `-ub`. A small same-family draft model can help.                |

## Binary Kernel Library

A prebuilt binary kernel library has been introduced for Adreno GPUs.
There is a Windows Arm64 build (`adreno-opencl-kernels.dll`) and an Android Arm64 build (`libadreno-opencl-kernels.so`).
The library contains prompt-processing kernels; token generation uses the builtin kernels.
The kernels available depend on the GPU:

| Kernels                                 | X2-90, X2-85, X2-45, Adreno 850 | Adreno 840 | X1-85 |
|:----------------------------------------|:-------------------------------:|:----------:|:-----:|
| `MUL_MAT`, Q4_0, Q4_K, Q8_0             | Yes                             | Yes        | Yes   |
| `MUL_MAT`, Q5_K, Q6_K                   | Yes                             | -          | Yes   |
| `MUL_MAT_ID`, Q4_0, Q4_1, Q4_K, Q6_K    | Yes                             | Yes        | -     |
| `MUL_MAT_ID`, MXFP4                     | Yes                             | Yes        | Yes   |
| `FLASH_ATTN_EXT`, F16 KV cache          | Yes                             | Yes        | -     |

Other GPUs, such as Adreno 830 and 750, use the builtin kernels.
On the X2-90, the library makes prompt processing (`pp512`) about 1.5x faster for dense models and 1.1x faster for an MoE model with K-quant experts, and leaves token generation unchanged.

The library is published at https://softwarecenter.qualcomm.com/catalog/item/Adreno_Kernel_Library_GGML.
Its use is subject to the license in the `license.txt` file shipped with it.

The library is enabled by default (`GGML_OPENCL_USE_ADRENO_BIN_KERNELS=ON`).

- **Download.** On Windows on ARM64 and Android on ARM64, CMake downloads the library version pinned in `ggml/src/ggml-opencl/CMakeLists.txt` during configuration (`GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=ON`).
  - The download is verified against a SHA256 hash.
  - If the download fails, configuration continues with a warning.
- **Install.** The build copies the library (`adreno-opencl-kernels.dll` on Windows, `libadreno-opencl-kernels.so` on Android) and `LICENSE-adreno-opencl-kernels.txt` alongside the executables.
  - The backend looks for the library next to the `ggml-opencl` library (or the executable in a static build) first, then by name through the system search (`LD_LIBRARY_PATH` on Android, `PATH` and the executable directory on Windows).
  - On Android, push the library to the device next to `libggml-opencl.so` (or the executable in a static build), or add its directory to `LD_LIBRARY_PATH`.
- **Another release.** Add `-DGGML_OPENCL_ADRENO_BIN_KERNELS_VERSION=<version>` and `-DGGML_OPENCL_ADRENO_BIN_KERNELS_SHA256=<sha256 of the zip>`; no need to edit the CMake file.
  - Without the hash, the download is not verified, and configuration prints a warning with the hash of the downloaded zip.
- **No download.** Add `-DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF`, then extract the library from the zip downloaded from the URL above and put it alongside the executables yourself.
- **At run time.** Kernels in the library that match the current GPU are loaded and used. If the library is missing, the builtin kernels are used.
- **Disable.** Add `-DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF` to disable the library entirely.

CONV_3D can use the library's GMEM programs on supported X2 GPUs with F32 input and F32 or F16 weights. If the DLL is absent, the requested CONV_3D program is missing or cannot be loaded, or the tensor does not meet the GMEM requirements, CONV_3D uses the generic OpenCL kernel.

MUL_MAT can use the library's GMEM programs on supported X2 GPUs with F32, F16 or Q8_0 weights and F32 or F16 activations, subject to the backend's existing type and precision support. Eligible tensors are contiguous, have matching batch dimensions, and have M, N and K of at least 128. Q8_0 weights must use the backend's single-batch structure-of-arrays layout. If the requested program is absent or incompatible, or the tensor does not meet the GMEM requirements, MUL_MAT uses the existing OpenCL matmul path. Set `GGML_OPENCL_DISABLE_MM_GMEM=1` to disable this path.

FLASH_ATTN_EXT can use GMEM on supported X2 GPUs with F32 queries and output and matching F32 or F16 K/V. Eligible tensors are contiguous, single-batch, have matching head counts and head dimensions of at least 64 divisible by 8, and have at least 64 queries and 64 padded KV rows. Masks, sinks, KV row lists, nonzero bias or softcap, and precision requests other than F32 or default use the existing attention paths. Source kernels own Q/K/V staging, online softmax, output rescaling, and output permutation; MM0 and MM1 reuse the ordinary MUL_MAT F32- and F16-accumulator binaries. No FA-specific binary programs are required. Missing source, compilation failures, or incompatible MM programs fall back to the existing attention paths. Set `GGML_OPENCL_DISABLE_FA_GMEM_BIN=1` to disable this path.


## CMake Options

The OpenCL backend has the following CMake options that control the behavior of the backend.

| CMake options                          | Default value  | Description                                             |
|:--------------------------------------:|:--------------:|:--------------------------------------------------------|
| `GGML_OPENCL_EMBED_KERNELS`            | `ON`           | Embed OpenCL kernels into the executable.               |
| `GGML_OPENCL_USE_ADRENO_KERNELS`       | `ON`           | Use kernels optimized for Adreno.                       |
| `GGML_OPENCL_USE_ADRENO_BIN_KERNELS`   | `ON`           | Allow using binary kernel lib for Adreno.               |
| `GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH` | `ON`           | Download the binary kernel lib for Adreno (Windows ARM64, Android ARM64). |
| `GGML_OPENCL_ADRENO_BIN_KERNELS_VERSION` | (pinned)     | Binary kernel lib release to download instead of the pinned one. |
| `GGML_OPENCL_ADRENO_BIN_KERNELS_SHA256`  | (pinned)     | SHA256 of the zip for `GGML_OPENCL_ADRENO_BIN_KERNELS_VERSION`. |

## Runtime Environment Variables

These environment variables are read when the backend starts.

| Variable                               | Default | Description |
|:---------------------------------------|:--------|:------------|
| `GGML_OPENCL_PLATFORM`                 | unset   | Select the OpenCL platform by index or by a substring of its name or vendor. |
| `GGML_OPENCL_DEVICE`                   | unset   | Select the device by index or by a substring of its name. |
| `GGML_OPENCL_KERNEL_CACHE_DIR`         | default directory | Program binary cache location, or `off` to disable it. See [Program Binary Cache](#program-binary-cache). |
| `GGML_OPENCL_ADRENO_USE_LARGE_BUFFER`  | unset   | When set, retry a failed allocation with `cl_qcom_large_buffer` on drivers that support it. |
| `GGML_OPENCL_PIN_DRIVER_CORES`         | `1`     | Android and Linux: keep the driver's threads on the fast CPU cores while the backend starts. `0` disables it. |
| `GGML_OPENCL_FA_GMEM`                  | `0`     | `1` enables [flash attention in on-chip memory](#flash-attention-in-on-chip-memory). |
| `GGML_OPENCL_FA_COOPMAT`               | on      | Adreno 850: `0` disables the flash attention kernels that use cooperative matrix. |
| `GGML_OPENCL_ADRENO_E17_QUIRKS`        | `0`     | `1` enables the workarounds for the E17 compiler. See [Known Issues](#known-issues). |
| `GGML_OPENCL_DISABLE_FUSION`           | unset   | When set, disable operator fusion. Useful to narrow down a wrong result. |

Other `GGML_OPENCL_*` variables in the source are for development and may change without notice.

## Flash Attention in On-Chip Memory

On Adreno A8x and X2 GPUs with `cl_qcom_onchip_global_memory`, flash attention with an F16 KV cache can keep its intermediate state in on-chip global memory. One kernel takes decode and small batches, up to 32 rows (batch size x attention heads) for each KV head, or 64 rows with fewer than 8 KV heads. Another one takes larger batches, when there are at least 8 KV heads or 1024 rows. When it has few workgroups, it splits the keys of each workgroup between several workgroups. Other batches, quantized KV caches, ALiBi and logit softcapping use the other flash attention paths.

This path is off by default. Set `GGML_OPENCL_FA_GMEM=1` to enable it.

## Decomposed Flash Attention

The P8 path rounds scratch row pitches for P and transposed V up to a multiple of 32 KiB before adding the existing 64-byte padding. This reduces cache conflicts when the KV length exceeds 16384 and the V head size is at most 256. Larger V heads keep the previous layout. The extra scratch space is less than 32 KiB per row at the default granule.

`GGML_OPENCL_FA_KV_PITCH_ROUND` sets the rounding granule in bytes to a positive power of two; `0` restores the previous layout. `GGML_OPENCL_FA_KV_PITCH_ROUND_MIN` sets the KV-length threshold (default `16384`), and `GGML_OPENCL_FA_KV_PITCH_ROUND_MAX_DV` sets the largest V head size to round (default `256`). These settings do not change the existing attention dispatch conditions.

## Program Binary Cache

Compiled `cl_program` binaries are cached on disk, so subsequent runs skip the expensive
compile-from-source step when nothing relevant has changed (kernel source, compile options,
device, driver, or platform version).

The cache is controlled with the `GGML_OPENCL_KERNEL_CACHE_DIR` environment variable:

| Value                                  | Behavior                                       |
|:---------------------------------------|:-----------------------------------------------|
| unset / empty / `1` / `default`        | Enabled in the platform default cache directory: `%LOCALAPPDATA%\llama.cpp\cl-cache` (Windows), `~/Library/Caches/llama.cpp/cl-cache` (macOS), `<temp dir>/llama.cpp/cl-cache` elsewhere. |
| `0` / `off` / `none` / `disable(d)`    | Disabled.                                      |
| any other value                        | Used verbatim as the cache directory path.     |

If the chosen directory cannot be created or used, the cache disables itself for the process
and kernels are compiled from source as usual. Set `GGML_OPENCL_KERNEL_CACHE_DEBUG=1` to
print a HIT/MISS/SAVE trace to stderr.

## Android

Ubuntu 22.04 is used for targeting Android. Make sure the following tools are accessible from command line,

* Git
* CMake 3.29
* Ninja
* Python3

### I. Setup Environment

1. **Install NDK**

```sh
cd ~
wget https://dl.google.com/android/repository/commandlinetools-linux-8512546_latest.zip && \
unzip commandlinetools-linux-8512546_latest.zip && \
mkdir -p ~/android-sdk/cmdline-tools && \
mv cmdline-tools latest && \
mv latest ~/android-sdk/cmdline-tools/ && \
rm -rf commandlinetools-linux-8512546_latest.zip

yes | ~/android-sdk/cmdline-tools/latest/bin/sdkmanager "ndk;26.3.11579264"
```

2. **Install OpenCL Headers and Library**

```sh
mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/KhronosGroup/OpenCL-Headers && \
cd OpenCL-Headers && \
cp -r CL ~/android-sdk/ndk/26.3.11579264/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include

cd ~/dev/llm

git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && \
cd OpenCL-ICD-Loader && \
mkdir build_ndk26 && cd build_ndk26 && \
cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/android-sdk/ndk/26.3.11579264/build/cmake/android.toolchain.cmake \
  -DOPENCL_ICD_LOADER_HEADERS_DIR=$HOME/android-sdk/ndk/26.3.11579264/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=24 \
  -DANDROID_STL=c++_shared && \
ninja && \
cp libOpenCL.so ~/android-sdk/ndk/26.3.11579264/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android
```

### II. Build llama.cpp

```sh
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && \
cd llama.cpp && \
mkdir build-android && cd build-android

cmake .. -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$HOME/android-sdk/ndk/26.3.11579264/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_OPENCL=ON

ninja
```

## Windows 11 Arm64

A Snapdragon X Elite device with Windows 11 Arm64 is used. Make sure the following tools are accessible from command line,

* Git
* CMake 3.29
* Clang 19
* Ninja
* Visual Studio 2022
* Powershell 7
* Python

Visual Studio provides necessary headers and libraries although it is not directly used for building.
Alternatively, Visual Studio Build Tools can be installed instead of the full Visual Studio.

> Note that building using Visual Studio's cl compiler is not supported. Clang must be used. Clang depends on libraries provided by Visual Studio to work. Therefore, Visual Studio must be installed. Alternatively, Visual Studio Build Tools can be installed instead of the full Visual Studio.

Powershell 7 is used for the following commands.
If an older version of Powershell is used, these commands may not work as they are.

### I. Setup Environment

1. **Install OpenCL Headers and Library**

```powershell
mkdir -p ~/dev/llm

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-Headers && cd OpenCL-Headers
mkdir build && cd build
cmake .. -G Ninja `
  -DBUILD_TESTING=OFF `
  -DOPENCL_HEADERS_BUILD_TESTING=OFF `
  -DOPENCL_HEADERS_BUILD_CXX_TESTS=OFF `
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && cd OpenCL-ICD-Loader
mkdir build && cd build
cmake .. -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install
```

### II. Build llama.cpp

```powershell

mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
mkdir build && cd build

cmake .. -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/dev/llm/llama.cpp/cmake/arm64-windows-llvm.cmake" `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DBUILD_SHARED_LIBS=OFF `
  -DGGML_OPENCL=ON
ninja
```

## Linux

The two steps just above also apply to Linux. When building for linux, the commands are mostly the same as those for PowerShell on Windows, but in the second step they do not have the `-DCMAKE_TOOLCHAIN_FILE` parameter, and then in both steps the backticks are replaced with back slashes.

If not installed already, install Git, CMake, Clang, Ninja and Python, then run in the terminal the following:

### I. Setup Environment

1. **Install OpenCL Headers and Library**

```bash
mkdir -p ~/dev/llm

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-Headers && cd OpenCL-Headers
mkdir build && cd build
cmake .. -G Ninja \
  -DBUILD_TESTING=OFF \
  -DOPENCL_HEADERS_BUILD_TESTING=OFF \
  -DOPENCL_HEADERS_BUILD_CXX_TESTS=OFF \
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install

cd ~/dev/llm
git clone https://github.com/KhronosGroup/OpenCL-ICD-Loader && cd OpenCL-ICD-Loader
mkdir build && cd build
cmake .. -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" \
  -DCMAKE_INSTALL_PREFIX="$HOME/dev/llm/opencl"
cmake --build . --target install
```

### II. Build llama.cpp

```bash
mkdir -p ~/dev/llm
cd ~/dev/llm

git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
mkdir build && cd build

cmake .. -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" \
  -DBUILD_SHARED_LIBS=OFF \
  -DGGML_OPENCL=ON
ninja
```

## Known Issues

- Adreno E17 compiler workarounds are disabled by default. If you encounter Flash Attention compilation failures or incorrect MoE results, set `GGML_OPENCL_ADRENO_E17_QUIRKS=1` before starting llama.cpp.
- Flash attention does not always improve performance. Compare `-fa on` and `-fa off` for your model, see [Performance Tips](#performance-tips).
- Currently OpenCL backend works on A6xx GPUs with recent drivers and compilers (usually found in IoT platforms).
  However, it does not work on A6xx GPUs found in phones with old drivers and compilers.
- On Adreno 7xx GPUs with the E031.41 compiler, the K-quant output layer of large-vocabulary models runs on the CPU, because the GPU kernel is slower there. Set `GGML_OPENCL_A7X_LMHEAD_CPU=0` to keep it on the GPU.
- If a large model fails to allocate GPU memory, set `GGML_OPENCL_ADRENO_USE_LARGE_BUFFER=1`, or reduce the context size (`-c`) or the number of offloaded layers (`-ngl`).
- If the output of a model looks wrong, try `GGML_OPENCL_DISABLE_FUSION=1`. If that fixes it, please open an issue with the model and the device.

## TODO

- Continue optimizing performance, including flash attention and the OpenCL C kernels
- Support more quantization formats
- Support vision-language (VL) models
- More kernels in the binary kernel library, for more GPUs and data types

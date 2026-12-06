# llama.cpp for FreeTPU Accelerator

> [!WARNING]
> **Precision & quality loss:** The FreeTPU backend currently accelerates `F32` `MUL_MAT` by dynamically quantizing weights and activations per row to `INT8` (`INT8 x INT8 -> INT32` on hardware). This causes noticeable perplexity degradation compared to CPU `F32` (for example, `SmolLM2-135M-Instruct-f32` WikiText-2 PPL increases from `18.92` to `19.43`). Ops with `GGML_PREC_F32`/`GGML_PREC_BF16`, attached source scales, small batches (`M < 16`), or `K > 133144` fall back to the CPU.

## Background

The FreeTPU backend offloads supported GGML operations to Google Tensor EdgeTPU hardware through the external [`libfreetpu`](https://github.com/freesilicon/freetpu) library.

## Hardware Support

| Hardware         | Status    | Verified                                      |
| ---------------- | --------- | --------------------------------------------- |
| Google Tensor G5 | Supported | Pixel 10 Pro Fold (Linux arm64, `libfreetpu`) |

Requires `/dev/edgetpu-soc` and `/dev/dma_heap/system` access at runtime. If unavailable, `FreeTPU` reports 0 devices and `llama.cpp` falls back to CPU.

## Data Types Supported

| Data Type | Status    | Notes                                                   |
| --------- | --------- | ------------------------------------------------------- |
| F32       | Supported | `MUL_MAT` only; dynamically quantized per row to `INT8` |

Quantized weight formats (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) are already supported in `libfreetpu` (with activation outlier peeling) and are planned next for `ggml-freetpu`.

## CMake Options

| CMake Option   | Default Value | Description                            |
| -------------- | ------------- | -------------------------------------- |
| `GGML_FREETPU` | `OFF`         | Compile llama.cpp with FreeTPU support |
| `FREETPU_ROOT` | `""`          | Override `libfreetpu` install prefix   |

## 1. Build `libfreetpu`

```sh
git clone https://github.com/freesilicon/freetpu
cd freetpu
cmake -S libfreetpu -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
cmake --install build --prefix /opt/freetpu
```

## 2. Build `llama.cpp`

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREETPU=ON \
    -DFREETPU_ROOT=/opt/freetpu
cmake --build build -j$(nproc)
```

## 3. Verify & Run

```sh
build/bin/llama-bench --list-devices
build/bin/test-backend-ops test -b FreeTPU -o MUL_MAT
```

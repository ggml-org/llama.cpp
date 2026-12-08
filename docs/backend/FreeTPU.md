# llama.cpp for FreeTPU Accelerator

> [!WARNING]
> **Precision & quality loss:** The FreeTPU backend currently supports `F32` matrix multiplication by downscaling to `INT8`. This causes noticeable quality degradation, compared to running it on the CPU. If possible, use an INT8-native model to reduce the quality degradation.

## Background

The FreeTPU backend offloads supported GGML operations to Google Tensor EdgeTPU hardware through the external [`libfreetpu`](https://github.com/freesilicon/freetpu) library.

## Hardware Support

| Hardware         | Status    | Verified                                      |
| ---------------- | --------- | --------------------------------------------- |
| Google Tensor G5 | Supported | Pixel 10 Pro Fold (Linux arm64, `libfreetpu`) |

Requires `/dev/edgetpu-soc`, `/dev/dma_heap/system`, and the Tensor G5 DIVE interpreter binary (`dive_interp_rv64.bin`, discoverable via `FREETPU_DIVE_INTERP_PATH` or standard firmware paths). If the device is unavailable, `FreeTPU` reports 0 devices and `llama.cpp` falls back to CPU.

## Data Types Supported

| Data Type | Status    | Notes                                                   |
| --------- | --------- | ------------------------------------------------------- |
| F32       | Supported | `MUL_MAT` only; dynamically quantized to `Q8_0` / `INT8` on hardware |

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

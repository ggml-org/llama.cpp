# llama.cpp for AMD XDNA

- [Overview](#overview)
- [Supported Hardware and OS](#supported-hardware-and-os)
- [Building](#building)
- [Device Selection](#device-selection)
- [Supported Operations and Data Types](#supported-operations-and-data-types)
- [Environment Variables](#environment-variables)

## Overview

The `ggml-xdna` backend accelerates `llama.cpp` inference directly on AMD Ryzen AI XDNA2 (AIE2P) Neural Processing Units through the mainline Linux `amdxdna` kernel driver (`/dev/accel/accel*`), without requiring an intermediate user-space runtime SDK.

It executes across three isolated AIE2P hardware overlays compiled from source (`ggml/src/ggml-xdna/kernels/` and `ggml/src/ggml-xdna/overlays/designs/`):

- `xdna2-gemm-bfp16`: prompt prefill matrix multiplication (`MUL_MAT`), fused RMS normalization and SwiGLU, chunked Gated Delta Net recurrence (`GATED_DELTA_NET`), and tiled Flash Attention (`FLASH_ATTN_EXT`).
- `xdna2-gemv-chain`: multi-phase chained token generation (`MUL_MAT` with native `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `BFP16` tile decoding, fused RMSNorm prologues, residual/SwiGLU epilogues, and single-token Gated Delta Net recurrence).
- `xdna2-moe`: Mixture-of-Experts (`MUL_MAT_ID`) routed and shared-expert evaluation with fused `gate + up + SwiGLU`, weighted expert reduction, and overlay-resident dense projections.

## Supported Hardware and OS

| Platform | Hardware | Kernel Driver | Status |
| :--- | :--- | :--- | :--- |
| Linux x86_64 | AMD Ryzen AI 300 Series (Strix Point / Krackan Point, XDNA2 8x6 AIE2P array) | `amdxdna` (`/dev/accel/accel*`) | Supported |
| Linux x86_64 (CI / no NPU) | Any x86_64 CPU via `GGML_XDNA_EMULATE=1` | None required | Supported |

Ensure your user belongs to the `render` (or `accel`) group so `/dev/accel/accel0` is accessible without root privileges.

## Building

### Building with AIE2P overlay compilation from source

Compiling the three `.pdi` overlays and `.manifest` files from source requires a Python virtual environment containing [`mlir-aie`](https://github.com/Xilinx/mlir-aie) (IRON) and the [`llvm-aie`](https://github.com/Xilinx/llvm-aie) (Peano) AIE2P compiler:

```bash
export MLIR_AIE_RELEASE=latest-wheels-5
export MLIR_AIE_VENV=/path/to/xdna-venv
uv venv "$MLIR_AIE_VENV"
uv pip install --python "$MLIR_AIE_VENV" mlir_aie \
    -f "https://github.com/Xilinx/mlir-aie/releases/expanded_assets/$MLIR_AIE_RELEASE" \
    -r "https://raw.githubusercontent.com/Xilinx/mlir-aie/refs/tags/$MLIR_AIE_RELEASE/utils/peano-requirements.txt"
```

Configure and build `llama.cpp` with `-DGGML_XDNA=ON`, `-DGGML_XDNA_BUILD_OVERLAYS=ON`, and `-DGGML_XDNA_MLIR_AIE_VENV`:

```bash
cmake -B build \
    -DGGML_XDNA=ON \
    -DGGML_XDNA_BUILD_OVERLAYS=ON \
    -DGGML_XDNA_MLIR_AIE_VENV="$MLIR_AIE_VENV"
cmake --build build --config Release -j $(nproc)
```

CMake compiles `xdna2-gemm-bfp16.{pdi,manifest}`, `xdna2-gemv-chain.{pdi,manifest}`, and `xdna2-moe.{pdi,manifest}` and places them alongside the built binaries (`build/bin/`).

### Building host code only (pre-built overlays or emulation)

If `-DGGML_XDNA_BUILD_OVERLAYS=OFF` (the default when `mlir-aie` is not installed, e.g. in CI), only the host library is compiled:

```bash
cmake -B build -DGGML_XDNA=ON
cmake --build build --config Release -j $(nproc)
```

At runtime, point `GGML_XDNA_OVERLAY_DIR` to a directory containing the compiled `.pdi` and `.manifest` files, or set `GGML_XDNA_EMULATE=1` to run the BFP16 arithmetic emulator on CPU without hardware or `.pdi` files:

```bash
GGML_XDNA_EMULATE=1 ./build/bin/test-backend-ops test -b XDNA0
```

## Device Selection

XDNA devices register as `XDNA0` (`XDNA1`, etc.) and are **strictly opt-in**:

- When `--device` is **omitted**, `llama.cpp` does **not** auto-select `XDNA0`; it automatically falls back to an available GPU (such as `Vulkan0`, `CUDA0`, or `ROCm0`), or directly to the `CPU` backend in a `CPU + XDNA` build.
- Pass `--device XDNA0` (or `-dev XDNA0`) explicitly to offload layers, KV caches, recurrent states, and compute graphs to the NPU:

```bash
./build/bin/llama-completion --list-devices
./build/bin/llama-completion -m model.gguf --device XDNA0 -p "Hello" -n 128
./build/bin/llama-bench -m model.gguf -p 512 -n 64 -r 3 -dev XDNA0
```

## Supported Operations and Data Types

- **Core accelerated operations**: `MUL_MAT`, `MUL_MAT_ID`, `GATED_DELTA_NET`, `FLASH_ATTN_EXT`, `CONV_1D_DW` / `SSM_CONV`, and fused graph patterns (`RMS_NORM`, `GLU` / `SWIGLU`, `ADD`, `MUL`, `SIGMOID`, `SILU`, `SOFTPLUS`, `CPY`, `SCALE`). See [docs/ops.md](../ops.md) for the full operator matrix.
- **Native NPU tile decoding**: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` (plus `Q5_1` / `Q5_0` on `xdna2-moe`), and block floating-point `BFP16` (`bfp16ebs8`). Other `ggml` weight types with `to_float` traits (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q2_K`, `Q3_K`, `MXFP4`, IQ types, etc.) are converted to `BFP16` during weight loading.

## Environment Variables

| Variable | Description |
| :--- | :--- |
| `GGML_XDNA_DEVICE` | Override `/dev/accel/accel<N>` device node path. |
| `GGML_XDNA_OVERLAY_DIR` | Directory searched for `xdna2-*.pdi` and `xdna2-*.manifest` files. |
| `GGML_XDNA_OVERLAY` / `GGML_XDNA_MANIFEST` | Explicit paths for the prompt GEMM/GDN overlay and manifest. |
| `GGML_XDNA_GEMV_OVERLAY` / `GGML_XDNA_GEMV_MANIFEST` | Explicit paths for the chained token-generation overlay and manifest. |
| `GGML_XDNA_MOE_OVERLAY` / `GGML_XDNA_MOE_MANIFEST` | Explicit paths for the Mixture-of-Experts overlay and manifest. |
| `GGML_XDNA_EMULATE` | Set to `1` to emulate AIE2P BFP16 `8x8` tile arithmetic on CPU without an NPU or `.pdi` files. |
| `GGML_XDNA_WEIGHTS_GB` | Cap host/NPU DMA weight cache memory in GiB (`0` = automatic limit based on system RAM). |
| `GGML_XDNA_PROMPT_FORMAT` | Prompt weight packing mode: `-1` auto (default), `0` `bfp16`, `1` `q6_K`, `2` `q8_0`. |
| `GGML_XDNA_STATS` / `GGML_XDNA_PROFILE` | Set to `1` to log per-overlay timing, command counts, and cache statistics on backend teardown. |
| `GGML_XDNA_NO_FUSE` | Set to `1` to disable graph-level operator fusions (for debugging individual ops). |
| `GGML_XDNA_NO_MOE` | Set to `1` to leave `MUL_MAT_ID` routed experts on CPU. |
| `GGML_XDNA_NO_GDN` | Set to `1` to leave `GATED_DELTA_NET` chunked recurrence on CPU. |

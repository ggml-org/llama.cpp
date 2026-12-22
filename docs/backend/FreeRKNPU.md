# llama.cpp for FreeRKNPU

> [!NOTE]
> FreeRKNPU converts F32 activations to F16. Small values can round to zero, so results may differ from CPU inference. F32 output does not guarantee F32 accumulation.

## Background

FreeRKNPU is a llama.cpp backend targeting Rockchip RK3588 and RK3588S NPUs through the external open-source [freerknpu](https://github.com/allbilly/freerknpu) runtime, with no proprietary RKNN SDK or runtime required. It shares host memory with the CPU and schedules unsupported operations on the CPU automatically.

## Software & Hardware Support

| Hardware                | Status    | Verified                                                       |
| ----------------------- | --------- | -------------------------------------------------------------- |
| Rockchip RK3588/RK3588S | Supported | Orange Pi 5, vendor `rknpu` (`6.1.99-rockchip-rk3588`)         |
| Rockchip RK3588/RK3588S | Supported | Orange Pi 5, mainline `rocket` (`6.18.67-current-rockchip64`) |

Mainline `rocket` requires Linux 6.18 or newer. [Hardware CI #76](https://github.com/allbilly/freerknpu/actions/runs/51067969187) tested both drivers before the single-row scheduling change described below.

GGML registers a device only if `freerknpu_probe()` succeeds. Initialization can still fail if the device becomes unavailable or another process holds an exclusive lock.

## Supported Data Types and Operations

FreeRKNPU offloads unscaled, default-precision 2D contiguous `MUL_MAT` (check [../ops.md](../ops.md) and [../ops/FreeRKNPU.csv](../ops/FreeRKNPU.csv)).

| Operation | Activations | Weights     | Output      | Shapes                         |
| --------- | ----------- | ----------- | ----------- | ------------------------------ |
| `MUL_MAT` | F32 `[M,K]` | F16 `[N,K]` | F32 `[M,N]` | `M=1..512`, `N=1..UINT32_MAX`, `K=1..4096` |

The table shows the default runtime limits. `freerknpu_prefers_matmul()` checks these limits and the driver's scheduling preference. On `rocket`, single-row operations (`M=1`, typical of token generation) stay on the CPU by default. Both drivers can offload larger supported operations. The vendor driver also offloads supported single-row operations.

The library handles tiling and alignment padding. FreeRKNPU prepares weights on first use in buffers marked `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`. On Linux, read-only model mappings can reuse prepared weights directly. Keep the file and mapping permissions unchanged for the lifetime of the buffer.

## CMake Options

| CMake Option     | Default Value | Description                       |
| ---------------- | ------------- | --------------------------------- |
| `GGML_FREERKNPU` | `OFF`         | Compile llama.cpp with FreeRKNPU  |

## Environment Variables

| Environment Variable | Default Value | Description                                                                                 |
| -------------------- | ------------- | ------------------------------------------------------------------------------------------- |
| `FREERKNPU_DRIVER`   | `auto`        | Driver selection: `auto` (`rknpu` then `rocket`), `rknpu`, `rknpu-exclusive`, or `rocket`   |
| `FREERKNPU_FORCE_MATMUL` | `0` | For supported `M=1` operations, use `cpu` for CPU, `1` for NPU, or `0` for the driver default. Larger shapes are unaffected. |

## Performance Tunables

| Option / Tool            | Default | Description                                                                          |
| ------------------------ | ------- | ------------------------------------------------------------------------------------ |
| `--flash-attn` / `-fa`   | `auto`  | Pass `-fa on` (or `-fa 1` in `llama-bench`) when using `-dev FreeRKNPU -ngl 99`      |
| `taskset -c 4-7`         | N/A     | Pin threads to the four Cortex-A76 cores on RK3588 to avoid Cortex-A55 decode jitter |

With `-dev FreeRKNPU -ngl 99`, `llama.cpp` turns `-fa auto` off because `FLASH_ATTN_EXT` runs on the CPU rather than on `FreeRKNPU`. Passing `-fa on` (or omitting `-dev FreeRKNPU -ngl 99` so `FreeRKNPU` acts as an `ACCEL` device with `-ngl 0`) keeps Flash Attention enabled for significantly faster prefill.

## 1. Install FreeRKNPU Runtime

The backend requires a compatible `freerknpu` 0.3.x CMake package, starting at 0.3.0. On Debian or Ubuntu, install the DRM headers first:

```sh
sudo apt-get update && sudo apt-get install -y libdrm-dev
```

Build and install a matching [freerknpu](https://github.com/allbilly/freerknpu) checkout from its parent directory:

```sh
git clone --branch v0.3.0 --depth 1 https://github.com/allbilly/freerknpu.git
cmake -S freerknpu -B freerknpu/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build freerknpu/build -j "$(nproc)"
cmake --install freerknpu/build
```

Verify hardware access (`0` passes, `77` means the driver is unavailable). Replace `rknpu` with `rocket` on mainline Linux:

```sh
freerknpu/build/test-matmul rknpu
```

## 2. Build llama.cpp

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREERKNPU=ON \
    -DCMAKE_PREFIX_PATH="$HOME/.local"
cmake --build build --config Release -j "$(nproc)"
```

For dynamically loaded backends, add `-DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON`. If `libfreerknpu.so` is installed outside the default loader path, add its `lib` directory to `LD_LIBRARY_PATH`.

## 3. Run and Verify

Run the `MUL_MAT` backend ops suite with all supported shapes enabled:

```sh
FREERKNPU_FORCE_MATMUL=1 build/bin/test-backend-ops test -b FreeRKNPU -o MUL_MAT
```

A passing run prints `Backend FreeRKNPU: OK`.

To regenerate the support table, query only `MUL_MAT`. Support mode checks the output node of each test. For composite operations such as `CONV_1D_DW`, a final reshape can pass even though the backend cannot run the convolution.

```sh
FREERKNPU_FORCE_MATMUL=1 build/bin/test-backend-ops support -b FreeRKNPU -o MUL_MAT --output csv > docs/ops/FreeRKNPU.csv
./scripts/create_ops_docs.py
```

Benchmark an F16 model on the A76 cores:

```sh
taskset -c 4-7 build/bin/llama-bench -m SmolLM2-135M-Instruct-F16.gguf \
    -p 512 -n 128 -r 3 -t 4 -dev FreeRKNPU -ngl 99 -fa 1
```

## Limitations

- Operations that request a specific activation or accumulator precision stay on the CPU.
- Only F16 weights are offloaded (`Q8_0` and other quantized models fall back to the CPU).
- Nonfinite activations, activation magnitudes above 65504, or runtime errors fail graph execution without retrying on the CPU.
- If the backend cannot verify a read-only file mapping, it keeps an extra F16 copy and compares it before reuse to detect host writes. Other buffer types and usages use `freerknpu_matmul` without caching.
- `FREERKNPU_DRIVER=rknpu-exclusive` holds an advisory lock for the session. Other FreeRKNPU processes can open the device but must wait to submit work in shared mode. A competing exclusive lock request fails.

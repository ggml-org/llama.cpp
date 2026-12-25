# llama.cpp for FreeRKNPU

> [!NOTE]
> FreeRKNPU converts F32 activations to F16. Small values can round to zero, so results may differ from CPU inference. F32 output does not guarantee F32 accumulation.

FreeRKNPU offloads matrix multiplication to the Rockchip RK3588 and RK3588S NPUs through the open-source [FreeRKNPU runtime](https://github.com/allbilly/freerknpu). It shares host memory with the CPU and requires no proprietary RKNN SDK or runtime.

## Software & Hardware Support

| Driver | Orange Pi 5 (RK3588S) kernel | Default for single rows (`M=1`) |
| --- | --- | --- |
| Vendor `rknpu` | `6.1.99-rockchip-rk3588` | NPU |
| Stock mainline `rocket` | `6.18.70-current-rockchip64` | CPU |
| Experimental patched `rocket` with synchronous batches | `6.18.70-current-rockchip64` | NPU |

For stock mainline Rocket, use Linux 6.18 or newer with the distribution driver (`sudo modprobe rocket`). See the [Rocket setup guide](https://github.com/allbilly/freerknpu/blob/main/docs/rocket.md) for driver identification, the optional patched driver build and load commands, and safety precautions.

Both modules use `FREERKNPU_DRIVER=rocket`. The runtime selects NPU decode when the driver advertises synchronous batches and read-only outputs with three cores and shared VM enabled. Older patched modules default to CPU decode. Restart llama.cpp after changing modules.

GGML registers a device only if `freerknpu_probe()` succeeds. Initialization can still fail if the device becomes unavailable.

## Supported Data Types and Operations

FreeRKNPU offloads unscaled `MUL_MAT` operations with contiguous 2D tensors and default precision. See the [operation support table](../ops.md) and [individual test cases](../ops/FreeRKNPU.csv).

| Operation | Activations | Weights     | Output      | Shapes                         |
| --------- | ----------- | ----------- | ----------- | ------------------------------ |
| `MUL_MAT` | F32 `[M,K]` | F16 `[N,K]` | F32 `[M,N]` | `M=1..512`, `N=1..UINT32_MAX`, `K=1..4096` |

The table shows the default runtime limits. The runtime handles tiling and padding. Both drivers offload supported multi-row operations, typical of prompt processing. For single-token generation, `freerknpu_prefers_matmul()` selects the single-row policy shown above. Unsupported operations stay on the CPU.

## CMake Options

| CMake Option     | Default Value | Description                       |
| ---------------- | ------------- | --------------------------------- |
| `GGML_FREERKNPU` | `OFF`         | Compile llama.cpp with FreeRKNPU  |

When OpenMP is enabled and available, the adapter requests four workers for F32 to F16 conversion of at least 65536 activations. Smaller inputs and builds with `GGML_OPENMP=OFF` use the serial conversion.

## Environment Variables

| Environment Variable | Default Value | Description                                                                                 |
| -------------------- | ------------- | ------------------------------------------------------------------------------------------- |
| `FREERKNPU_DRIVER`   | `auto`        | Driver selection: `auto` (`rknpu` then `rocket`), `rknpu`, `rknpu-exclusive`, or `rocket`   |
| `FREERKNPU_ROCKET_CORES` | `3` | Use up to three Rocket queues, or set `1` for a single-queue comparison. |
| `FREERKNPU_FORCE_MATMUL` | `0` | For supported `M=1` operations, use `cpu` for CPU, `1` for NPU, or `0` for the driver default. Larger shapes are unaffected. |
| `FREERKNPU_PROFILE` | `0` | Set to `1` to print successful matrix multiplications and driver submissions to stderr when each device closes. Counts include warmup. |

## 1. Install FreeRKNPU Runtime

The backend requires a compatible `freerknpu` 0.3.x CMake package, starting at 0.3.0. On Debian or Ubuntu, install the DRM headers first:

```sh
sudo apt-get update && sudo apt-get install -y build-essential cmake git libdrm-dev
```

Clone, build and install the tested FreeRKNPU 0.3.0 revision:

```sh
git clone https://github.com/allbilly/freerknpu.git
git -C freerknpu checkout --detach b5d786b0bf86ec19b959a0b312abc9a172a1917b
cmake -S freerknpu -B freerknpu/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --build freerknpu/build -j "$(nproc)"
cmake --install freerknpu/build
```

Verify hardware access (`0` passes, `77` means the driver is unavailable). Replace `rknpu` with `rocket` on mainline Linux:

```sh
freerknpu/build/test-matmul rknpu
```

## 2. Build llama.cpp

From the root of the llama.cpp repository, run:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_FREERKNPU=ON \
    -DLLAMA_BUILD_TESTS=ON \
    -DCMAKE_PREFIX_PATH="$HOME/.local"
cmake --build build --config Release -j "$(nproc)"
```

For dynamically loaded backends, add `-DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON` to the configure command. If the loader cannot find `libfreerknpu.so`, run:

```sh
export LD_LIBRARY_PATH="$HOME/.local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## 3. Run and Verify

Run the `MUL_MAT` backend ops suite with all supported shapes enabled:

```sh
FREERKNPU_FORCE_MATMUL=1 build/bin/test-backend-ops test -b FreeRKNPU -o MUL_MAT
```

A passing run prints `Backend FreeRKNPU: OK`.

To regenerate the support table, filter for `MUL_MAT`. Composite tests can report support for just their final reshape.

```sh
FREERKNPU_FORCE_MATMUL=1 build/bin/test-backend-ops support -b FreeRKNPU -o MUL_MAT --output csv > docs/ops/FreeRKNPU.csv
./scripts/create_ops_docs.py
```

Benchmark an F16 model on the four Cortex-A76 cores (`taskset -c 4-7`). Flash Attention runs on the CPU. Enable it explicitly with `-fa on` (`-fa 1` in `llama-bench`) because automatic selection can disable it when offloading layers.

```sh
taskset -c 4-7 build/bin/llama-bench -m SmolLM2-135M-Instruct-F16.gguf \
    -p 512 -n 128 -r 3 -t 4 -dev FreeRKNPU -ngl 99 -fa 1
```

## Limitations

- Operations that request a specific activation or accumulator precision stay on the CPU.
- Matrix multiplications with quantized weights stay on the CPU.
- Nonfinite activations, activation magnitudes above 65504, or runtime errors fail graph execution without retrying on the CPU.
- FreeRKNPU caches prepared model weights. Keep the mapped file and its permissions unchanged while the model is loaded. If the backend cannot verify a read-only file mapping, it keeps an extra F16 copy of cached weights to detect changes.
- `FREERKNPU_DRIVER=rknpu-exclusive` holds an advisory lock for the session. Other FreeRKNPU processes can open the device but must wait to submit work in shared mode. A competing exclusive lock request fails.

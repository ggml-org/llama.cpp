# Hexagon Distilled Backends

Dedicated Snapdragon Hexagon NPU (HTP) distilled plugins for `llama.cpp`. Each plugin runs the full transformer forward pass inside a single FastRPC call per step using HVX, HMX, and an 8-worker SPMD thread pool with zero host-side per-op synchronization.

## Supported Models

| Model | Plugin | DSP Archs | Guide |
| --- | --- | --- | --- |
| Qwen3.5-4B | `libllama-distilled-qwen35-hexagon.so` | `v81`, `v85` | [qwen3.5-4b.md](qwen3.5-4b.md) ([backport ideas](qwen3.5-4b-backport-ideas.md)) |

## Building and Deploying

Use `scripts/snapdragon/build.py` with `--distilled`:

```sh
# Full Android build (binaries + ggml backends + distilled plugins) and push to ADB device
./scripts/snapdragon/build.py --target adb:<serial> --distilled --push

# Fast incremental rebuild of distilled plugins only (both v81 and v85)
./scripts/snapdragon/build.py --target adb:<serial> --distilled --distilled-only --push

# Enable compile-time DMA/HVX/HMX worker trace instrumentation (for GGML_HEXAGON_PROFILE=3)
./scripts/snapdragon/build.py --target adb:<serial> --distilled --distilled-only --distilled-trace --push
```

All distilled NPU libraries are built for `LLAMA_DISTILLED_HEXAGON_ARCHS="v81;v85"` by default (`libdistilled-*-htp-v81.so`, `libdistilled-*-htp-v85.so`).

## Running on Device

Ensure `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` include the directory containing the distilled `.so` files:

```sh
cd /data/local/tmp/llama.cpp/bin
export LD_LIBRARY_PATH=/data/local/tmp/llama.cpp/lib
export ADSP_LIBRARY_PATH="/data/local/tmp/llama.cpp/lib;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"

./llama-cli -m /data/local/tmp/gguf/Qwen3.5-4B-Q4_0.gguf \
  -p "Hello" -n 128 --ctx-size 32768
```

## Profiling and Tracing Contract

Every Hexagon distilled plugin MUST expose the same host-facing profiling and tracing interface as `ggml-hexagon` (do not use `FARF`/logcat-only timing hacks):

- **Shared definitions**: `common/<model>-trace.h` (`PROF_NONE=0`, `PROF_BASIC=1`, `PROF_PMU=2`, `PROF_TRACE=3`, `stage_prof`, `htp_trace_desc`, `hex_cycles`, `hex_read_pmu`) and `set_profiler` in the FastRPC `.idl`.
- **Transfer buffers**: `stage_prof_off` and `trace_evt_off` in `io_arena`, populated on-DSP and printed on host `stderr` (`profile-op` / `OPBATCH` / `trace-evt` lines compatible with the Hexagon profile post-processing script).
- **Environment variables**: `GGML_HEXAGON_PROFILE=1|2|3` (or `LLAMA_DISTILLED_PROFILE=1|2|3`) and `GGML_HEXAGON_OPTRACE` (mode `3` requires `--distilled-trace`).

## Auditing NPU Kernels

Follow [docs/backend/snapdragon/developer.md](../../backend/snapdragon/developer.md) when modifying NPU kernels: no scalar libm calls (`expf`, `log1pf`, `sqrtf`, `cosf`, `sinf`), no in-loop float promotions, no in-loop software divides, and keep SPMD worker stack frames well under 16 KB.

Verify compiled DSP `.so` files with `ggml-hexagon-inspect.py`:

```sh
python3 scripts/snapdragon/ggml-hexagon-inspect.py \
  --lib build-adb/src/distilled/qwen3.5-4b/hexagon/libdistilled-qwen35-htp-v85.so \
  --promotions --swdiv
```

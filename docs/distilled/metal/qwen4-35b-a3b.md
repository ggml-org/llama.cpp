# Qwen4-35B-A3B Distilled Metal Plugin

This plugin provides a fused Metal 4 engine for `Qwen4-35B-A3B` (`arch=qwen4exp`) on Apple Silicon (Metal 4). It runs all 40 layers (30 Gated DeltaNet + 10 Full-Attention with 4-head sparse indexer, Hyper-Connections, host-mmap `blk.1` Per-Layer Embeddings, and 256-expert top-8 + shared-expert MoE) plus single-context Multi-Token Prediction (`blk.40` MTP) directly on the GPU without a separate draft context.

Supported weight types (including mixed-quant GGUFs): `IQ4_NL`, `Q4_0`, `Q8_0`, `Q6_K`, `F16`, `BF16`, and `F32` for linear/MoE projections, with per-tensor requirements matching standard quantizations (`token_embd.weight` and `output.weight` require `Q8_0` or `Q6_K`; `per_layer_token_embd.weight` supports all of the above except `Q6_K`; `ple_conv1d.weight` requires `F16` or `F32`; MoE routers require `F32`, `BF16`, or `F16`; norm and GDN conv/state tensors require `F32`). Unsupported mixed-quant GGUFs automatically fall back to `ggml-metal` during probing. Because all GEMV, 8x8 MMA, `matmul2d`, and MoE kernels are templated over small block-dequant helpers in `shaders/common.metal` and `loader.mm`, additional quantization types (e.g. `Q4_K`, `Q5_K`) can be added straightforwardly if needed. The attention KV cache supports both native `F16` (default, `-ctk f16 -ctv f16`) and planar `Q8_0` (`-ctk q8_0 -ctv q8_0`).

Build `llama.cpp` with distilled plugins enabled (`-DLLAMA_DISTILLED=ON`, plus `-DLLAMA_BUILD_SERVER=ON` if you want `llama-server`):

```sh
cmake -B build -DLLAMA_DISTILLED=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build -j
```

Download the `IQ4_NL` GGUF model (34.7 GB; runs fully resident on Macs with >= 48 GB unified memory, or automatically streams routed MoE experts from SSD through an 8-10 GB GPU cache on 16-24 GB Macs):

```sh
curl -L -o Qwen4-35B-A3B-IQ4_NL.gguf \
  "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-IQ4_NL.gguf?download=true"
```

## CLI Example (`llama-cli`)

Use `--spec-type draft-mtp --spec-draft-n-max 1` (or `2`) to enable single-context fused MTP: `n_draft=1` is slightly faster on general/reasoning text (fewer unique MoE experts verified per round), while `n_draft=2` can pull ahead on highly predictable or long-context retrieval prompts. Pass `LLAMA_DISTILLED_AUTO_REPACK=1` to automatically repack on first run into `<stem>-repacked-metal-v1.gguf` for near-instant (~0.3 s) zero-copy startup on subsequent runs. The plugin chunks prefill internally up to 2048 tokens regardless of `-ub`. Set `LLAMA_DISTILLED=0` to compare against stock `ggml-metal`:

```sh
LLAMA_DISTILLED=1 LLAMA_DISTILLED_AUTO_REPACK=1 ./build/bin/llama-cli \
  -m Qwen4-35B-A3B-IQ4_NL.gguf \
  -ngl 99 -c 65536 \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --temp 0 --seed 42 -n 256 --single-turn \
  -p "Explain how Apple Silicon unified memory works:"
```

To test long-context prompts from a file, replace `-p "..."` with `-f prompt.txt`. For interactive chat, omit `--single-turn` and `-n 256`.

## Local Server Example (`llama-server`)

Start an OpenAI-compatible local server with fused MTP and zero-copy auto-repack enabled (pass `-np 1` on 48 GB Macs so `llama-server` does not allocate 4 parallel 64K slots):

```sh
LLAMA_DISTILLED=1 LLAMA_DISTILLED_AUTO_REPACK=1 ./build/bin/llama-server \
  -m Qwen4-35B-A3B-IQ4_NL.gguf \
  -ngl 99 -c 65536 -np 1 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 8080
```

## Useful Environment Variables

- `LLAMA_DISTILLED=1|0`: Enable or disable the distilled plugin (enabled by default when built with `-DLLAMA_DISTILLED=ON`).
- `LLAMA_DISTILLED_AUTO_REPACK=1|replace`: Automatically repack stock GGUFs into a sidecar `<stem>-repacked-metal-v1.gguf` (or replace in-place with `replace`) on first load.
- `LLAMA_DISTILLED_EXPERT_CACHE_SIZE=<size>`: Override total GPU expert cache + prefill ring budget (accepts `K`/`M`/`G` suffix; bare number defaults to MiB; clamped `[512M, 64G]`). When smaller than total routed experts (~18.7 GiB), enables MoE-from-Flash streaming (for example `8G`, `10G`, or `8192M`). When unset, the plugin stays fully resident if the model fits inside `recommendedMaxWorkingSetSize` with >= 4 GiB headroom, and auto-sizes streaming otherwise.
- `LLAMA_DISTILLED_EXPERT_RESIDENT=1|0`: `1` (default) uses resident mode when the full model fits in unified memory; `0` forces streaming mode (defaults to `8G` if `LLAMA_DISTILLED_EXPERT_CACHE_SIZE` is unset).
- `LLAMA_DISTILLED_IO_THREADS=<N>`: Worker threads for `F_NOCACHE` `pread` and inline NEON AoS->SoA repacking in streaming mode (default `8`, clamped `[1, 16]`).
- `LLAMA_DISTILLED_PIN_MTP_EXPS=0|1|2`: Control `blk.40` MTP routed expert placement in streaming mode (`0` = stream through shared cache, `1` = auto [default: pin ~432 MiB when budget >= 4096 MiB or resident], `2` = always pin).
- `LLAMA_DISTILLED_VERBOSE=1` / `GGML_METAL_VERBOSE=1`: Print resident/streaming mode, cache/ring sizing, and end-of-run cache hit/miss/eviction and IO wait stats.
- `LLAMA_DISTILLED_PROFILE=1|2|3`: Print GPU timing summary on exit (`1` = per-stage decode, `2` = single-command-buffer verify + draft totals, `3` = per-stage prefill).
- `GGML_METAL_CAPTURE_COMPUTE=<N>`: Capture the N-th ubatch to `/tmp/perf-metal-<pid>.gputrace` for Xcode Metal Debugger (requires `METAL_CAPTURE_ENABLED=1`).

## MoE-from-Flash Streaming (16-24 GB Macs)

In streaming mode, only embeddings, non-MoE trunk weights, and (optionally) `blk.40` MTP experts stay pinned (~3.0-3.7 GiB). Routed MoE experts stream directly from SSD via `F_NOCACHE` `pread` into a unified multi-pool 4-bit LFU-CLOCK GPU cache (`MTLResourceStorageModeShared`):

- **Decode / MTP verify (`T <= 4`)**: All 40 layers are encoded into one `MTLCommandBuffer` using `MTLSharedEvent` doorbells. Phase 1 (shared expert Gate+Up) overlaps CPU wakeup and cache lookup; Phase 2 (`HITS + SHARED` Gate+Up and Down) overlaps SSD `pread`s for misses; Phase 3 (`MISSES` Gate+Up and Down) uses Metal indirect threadgroup dispatch (`0` TGs on 0-miss layers, with a single-signal fast path).
- **Prefill (`T > 4`)**: Short turns (`T <= 32`) use cache prefill (only reading missing active experts). Long prompts carve an adaptive 2- or 3-slot ring out of the tail of `cache_buf` (adding a 3rd ring slot only when it costs zero Bresenham slabs) while Bresenham-selected layers fill non-ring cache slabs directly for zero-IO reuse on subsequent chunks. On the final ring chunk, the plugin harvests the prompt-hottest top-`K` experts of non-Bresenham layers from `ring_buf` into trimmed Bresenham slots in DRAM (zero extra SSD reads), warming all 40 layers before decode token 0. During decode, 100% of the tail ring region is reclaimed as normal LFU-CLOCK cache slots. Low-memory budgets without room for a ring automatically fall back to chunked cache prefill.
- **Dual format support**: Pre-repacked `metal-v1` GGUFs use zero-copy direct `pread` into GPU cache slots (~0.7-0.8 s load); stock vanilla GGUFs load non-expert weights directly via `F_NOCACHE` `pread` (~1.1 s load without polluting the macOS page cache) and run inline NEON AoS->SoA repacking on miss/ring with identical output.

### Prefill Ring and Bresenham Slab Scheduling

During long-prompt prefill (`T > 32`), nearly all 256 routed experts in each layer are active. Reading those experts one by one through a decode cache would thrash slots and issue many small reads, so the plugin switches to streaming whole layers through a 2- or 3-slot ring buffer carved from the tail of `cache_buf` (which is reclaimed as normal decode cache slots once prefill finishes).

For multi-chunk prompts (for example a 4K prompt processed as two 2048-token chunks), the non-ring head of `cache_buf` can hold `K` full 256-expert layers (for example 13/40 layers at 8 GiB or 18/40 layers at 10 GiB). Rather than caching layers `0..K-1` contiguously, the plugin selects which `K` layers to keep using Bresenham spacing (`pick * total <= idx * cap` per size pool), which spreads cached layers evenly across all 40 layers:

- **Why spacing matters**: With contiguous caching (`0..K-1`), later chunks execute layers `0..K-1` with zero SSD activity and then hit `40 - K` consecutive SSD-bound layers with less overlap. With Bresenham spacing (`cached, streamed, cached, streamed, ...`), each zero-IO cached layer gives the background `F_NOCACHE` reader thread a GPU compute window to prefetch the next streamed layer into the ring buffer ahead of the GPU.
- **Layer 0 and outlier sizing**: Layer 0 is always selected first (`idx = 0`), removing cold-start IO latency at the start of chunk 1+. If a single layer has a larger weight size than the rest (for example layer 39 in mixed-quant GGUFs), it is also reserved in a non-ring cache slab so the temporary ring slots only need to be sized for the remaining layers.

### Architectural Differences vs Mainline `--moe-cache-mib`

Mainline `llama.cpp` provides a general-purpose, backend-agnostic MoE expert cache (`--cpu-moe --moe-cache-mib <MiB>` in `src/llama-moe-cache.cpp`) that works across GGML models and backends. The distilled Metal plugin uses a model- and Metal-specific streaming design. Key architectural differences:

- **Command submission and sync**: Mainline `--moe-cache-mib` splits the GGML compute graph at MoE layer boundaries so the host can inspect router outputs, update the cache, upload misses, and optionally compute uncached experts on the CPU (`--moe-cache-cpu-share`). The distilled Metal plugin encodes all 40 decode layers into a single `MTLCommandBuffer` and coordinates host IO via `MTLSharedEvent` 2-phase doorbells, overlapping CPU lookup with the shared expert and SSD reads with cached-hit expert GEMVs, while running all expert compute on the GPU.
- **Prefill path**: Mainline `--moe-cache-mib` uses the same per-layer cache lookup and optional CPU offload path for prefill and decode. The distilled Metal plugin uses a dedicated tail-carved ring buffer with Bresenham full-layer slab reuse for long prefill (`T > 32`), and reclaims the ring memory for decode slots afterward.
- **File I/O and OS page cache**: Mainline `--moe-cache-mib` reads cache misses through host `mmap` (which uses the OS page cache when RAM is available) and automatically switches to `F_NOCACHE` (macOS) / `O_DIRECT` (Linux) when the mapped file exceeds `1.2 x` available host RAM, or when `LLAMA_MOE_CACHE_DIRECT_IO=1` is set. The distilled Metal plugin always opens expert files with `F_NOCACHE` so streaming footprint stays bounded by `LLAMA_DISTILLED_EXPERT_CACHE_SIZE` regardless of total host RAM.

### Recommended Streaming Config (Near-Resident Speed)

To stay closest to full-RAM resident performance while using 8-10 GiB of expert cache (use `8G` on 16 GB Macs, `10G` on 24 GB Macs, or leave `LLAMA_DISTILLED_EXPERT_CACHE_SIZE` unset on 48+ GB Macs to auto-select resident mode):

```sh
LLAMA_DISTILLED=1 LLAMA_DISTILLED_AUTO_REPACK=1 \
LLAMA_DISTILLED_EXPERT_CACHE_SIZE=10G ./build/bin/llama-cli \
  -m Qwen4-35B-A3B-IQ4_NL-repacked-metal-v1.gguf \
  -ngl 99 -c 16384 -b 2048 -ub 2048 \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 \
  --temp 0 --seed 42 -n 256 --single-turn \
  -p "Explain how Apple Silicon unified memory works."
```

Key flags in this combination:
- **`metal-v1` (`LLAMA_DISTILLED_AUTO_REPACK=1`)**: `0.7-0.8 s` load, `-3 GiB` lower footprint vs vanilla GGUF, `+20-26%` faster decode, and `+10-12%` faster 4K prefill.
- **`-ctk q8_0 -ctv q8_0`**: halves KV memory while matching or beating F16 KV decode throughput (`45.5-46.0 t/s` with MTP).
- **`--spec-type draft-mtp --spec-draft-n-max 1`**: default `LLAMA_DISTILLED_PIN_MTP_EXPS=1` auto-pins `blk.40` (`432 MiB`) for zero-IO drafting, reaching `45.5 t/s` short / `39.9 t/s` 4K at `8G` (~95% of non-MTP resident `47.7 t/s`) and `46.0 t/s` short / `42.5 t/s` 4K at `10G`.
- **`-b 2048 -ub 2048`**: keeps 4K prefill to 2 ring passes instead of 3, avoiding a 50% SSD read penalty (`702 t/s` non-MTP / `583 t/s` MTP at `10G`), with default `LLAMA_DISTILLED_IO_THREADS=8`.

### Measured Benchmarks (Apple M4 Pro, `Qwen4-35B-A3B-IQ4_NL`, `-c 16384`, `-b 2048 -ub 2048`, `-n 256`, `--temp 0`)

Short prompt (`llama-completion` 2-token prompt without MTP; `llama-cli` short prompt with `--spec-type draft-mtp --spec-draft-n-max 1`):

| Mode | Format | KV | MTP | Load (s) | Decode (t/s) | Cache Hit | Peak Footprint (GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Resident | `metal-v1` | F16 | off | 8.72 | 47.7 | - | 21.7 pinned (1.25 dirty) |
| Resident | `metal-v1` | Q8_0 | off | 5.31 | 52.1 | - | 21.7 pinned (1.10 dirty) |
| Resident | `metal-v1` | F16 | `n=1` | - | 55.4 | - | 22.4 pinned (1.53 dirty) |
| Resident | `metal-v1` | Q8_0 | `n=1` | - | 61.2 | - | 22.4 pinned (1.37 dirty) |
| 8 GiB Cache | `metal-v1` | F16 | off | 0.74 | 33.1 | 92.5% | 9.27 |
| 8 GiB Cache | `metal-v1` | Q8_0 | off | 0.72 | 34.6 | 92.5% | 9.12 |
| 8 GiB Cache | `metal-v1` | F16 | `n=1` (pin) | - | 44.2 | 90.5% | 9.54 |
| 8 GiB Cache | `metal-v1` | F16 | `n=1` (stream) | - | 42.1 | 90.6% | 9.54 |
| 8 GiB Cache | `metal-v1` | Q8_0 | `n=1` (pin) | - | 45.5 | 89.8% | 9.38 |
| 10 GiB Cache | `metal-v1` | F16 | off | 0.80 | 35.9 | 93.3% | 11.26 |
| 10 GiB Cache | `metal-v1` | Q8_0 | off | 0.77 | 35.8 | 93.3% | 11.12 |
| 10 GiB Cache | `metal-v1` | F16 | `n=1` (pin) | - | 44.2 | 92.1% | 11.54 |
| 10 GiB Cache | `metal-v1` | Q8_0 | `n=1` (pin) | - | 46.0 | 91.4% | 11.38 |
| 8 GiB Cache | vanilla | F16 | off | 1.09 | 26.2 | 92.5% | 12.19 |

4K prompt (3,577 tokens with 4 needle-in-a-haystack secrets, `-n 256`; all runs retrieved 4/4 secrets verbatim):

| Mode | Format | KV | MTP | Prefill (t/s) | Decode (t/s) | Cache Hit | Peak Footprint (GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Resident | `metal-v1` | F16 | off | 788.4 | 49.0 | - | 21.7 pinned (1.27 dirty) |
| Resident | `metal-v1` | Q8_0 | off | 790.7 | 48.3 | - | 21.7 pinned (1.13 dirty) |
| Resident | `metal-v1` | F16 | `n=1` | 686.5 | 65.2 | - | 22.4 pinned (1.54 dirty) |
| 8 GiB Cache | `metal-v1` | F16 | off | 683.0 | 32.3 | 90.8% | 9.33 |
| 8 GiB Cache | `metal-v1` | Q8_0 | off | 685.7 | 31.3 | 89.5% | 9.18 |
| 8 GiB Cache | `metal-v1` | F16 | `n=1` (pin) | 572.5 | 39.7 | 79.0% | 9.60 |
| 8 GiB Cache | `metal-v1` | F16 | `n=1` (stream) | 570.8 | 38.8 | 78.4% | 9.59 |
| 8 GiB Cache | `metal-v1` | Q8_0 | `n=1` (pin) | 572.8 | 39.9 | 78.2% | 9.43 |
| 10 GiB Cache | `metal-v1` | F16 | off | 702.4 | 34.2 | 93.8% | 11.32 |
| 10 GiB Cache | `metal-v1` | Q8_0 | off | 701.5 | 33.1 | 91.6% | 11.18 |
| 10 GiB Cache | `metal-v1` | F16 | `n=1` (pin) | 582.0 | 42.0 | 82.2% | 11.59 |
| 10 GiB Cache | `metal-v1` | Q8_0 | `n=1` (pin) | 582.5 | 42.5 | 81.4% | 11.43 |
| 8 GiB Cache | vanilla | F16 | off | 625.8 | 31.0 | 89.9% | 12.25 |

## Pre-repacking for Zero-Copy Startup (`llama-distilled-repack`)

Stock GGUFs are repacked from AoS to SoA (`[qs] || [scales]`) in anonymous Metal buffers on every startup (~18 s). You can pre-repack once into 16 KB page-aligned SoA arenas (keeping the 11.52 GB PLE table verbatim in host `mmap` and pre-building the `Q4_0` MTP shadow head) so subsequent runs load in ~0.3 s via zero-copy `mmap` (`newBufferWithBytesNoCopy`) with clean file-backed VM pages:

```sh
# Repack to a new file (~1 min)
./build/bin/llama-distilled-repack \
  -i Qwen4-35B-A3B-IQ4_NL.gguf \
  -o Qwen4-35B-A3B-IQ4_NL-repacked-metal-v1.gguf \
  --plugin qwen4-35b-a3b-metal

# Or atomically replace in place (requires temporary free space for one copy)
./build/bin/llama-distilled-repack \
  -i Qwen4-35B-A3B-IQ4_NL.gguf \
  --in-place \
  --plugin qwen4-35b-a3b-metal
```

Alternatively, pass `LLAMA_DISTILLED_AUTO_REPACK=1` (writes `<stem>-repacked-metal-v1.gguf` and loads it automatically on all future runs) or `LLAMA_DISTILLED_AUTO_REPACK=replace` (repacks and atomically replaces the input file) when launching `llama-cli` or `llama-server`. Re-running on an already-repacked file is a no-op. Note that repacked files set `distilled.layout = metal-v1` (with `distilled.manifest`) and are intended for the distilled Metal plugin (`LLAMA_DISTILLED=1`).

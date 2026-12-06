# OpenVINO backend developer documentation

These pages cover the internals of the OpenVINO backend on CPU, GPU and NPU, and the options for development and debugging.

- Build steps, device selection, validated models and the user environment variables: [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md).
- Commands for each task: [COOKBOOK.md](COOKBOOK.md).

| Document | Content |
|---|---|
| This page | How the backend works, source layout, compiled model cache, KV cache binding, KV-only prefill, NPU host gather, Qwen MTP, multimodal input |
| [COOKBOOK.md](COOKBOOK.md) | Recipes: build scripts, Docker, devices, cache, memory, large MoE models, speculative decoding, image input, perplexity, profiling and debug dumps |
| [OpenVINO-ENV-VARS.md](OpenVINO-ENV-VARS.md) | Debug output, switches for default optimizations, experimental options, memory optimization, plugin properties, older variable names |
| [OPENVINO-RECURRENT-CACHE.md](OPENVINO-RECURRENT-CACHE.md) | Qwen recurrent cache on GPU: buffer ownership, replay graph contract, convolution cache stores |
| [MTP-SAMPLING-GRAPH.md](MTP-SAMPLING-GRAPH.md) | Multi-slot MTP draft graph: sampler behavior, graph layout, active slots, runtime row selection, compiled-model reuse |

Contents of this page:

- [How the backend works](#how-the-backend-works)
- [Source layout](#source-layout)
- [Compiled model cache](#compiled-model-cache)
- [KV cache binding](#kv-cache-binding)
- [KV-only prefill](#kv-only-prefill)
- [NPU host gather](#npu-host-gather)
- [Qwen MTP](#qwen-mtp)
- [Multimodal](#multimodal)

## How the backend works

When a `ggml_cgraph` is dispatched to the OpenVINO backend, it:

- Walks the GGML graph and identifies inputs, outputs, weights, and KV cache tensors.
- Translates the GGML operations into an `ov::Model` using OpenVINO's frontend API.
- Compiles and caches the model for the target device.
- Binds GGML tensor memory to OpenVINO inference tensors and runs inference.

## Source layout

Backend files, relative to `ggml/src/ggml-openvino/`, and OpenVINO GPU plugin parts:

| File | Content |
|---|---|
| `ggml-openvino.cpp` | Backend, device and buffer interfaces; op support checks, including the replay op checks |
| `ggml-openvino-extra.cpp` | Registry of the environment variables, value checks and device selection |
| `ggml-decoder.cpp` | Dynamic dimensions, control inputs, output names and the `cgraph_ov.txt` dump |
| `utils.cpp` | Compute-branch filtering, compiled reuse, input/output binding, and replay writeback through `query_state()` |
| `model-cache.cpp` | Compiled model cache on disk: cache key (`cache_settings[]`) and source file identity |
| `ggml-quants.cpp` | Extraction and requantization of the GGUF weights |
| `device/npu_config.cpp`, `device/npu_quant_policy.cpp` | NPU plugin properties and NPU weight layouts |
| `openvino/translate_session.cpp` | Runtime sampling aliases, model construction and replay `Assign` sinks |
| `openvino/recurrent_replay_fusion.cpp` | GGML group recognition and standard-op replay translation |
| `openvino/op/` | One translator for each GGML op. `recurrent_replay_graph.hpp` emits the replay pattern. |
| `openvino/pass/` | OpenVINO graph passes, for example `keep_cache_results.cpp` for the KV-only prefill |
| OV `recurrent_replay_fusion.cpp` and `recurrent_cache_replay` | Structural matching, writable-input validation, source staging and GPU computation |

## Compiled model cache

`GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` exports compiled graphs. Commands: [Compiled model cache](COOKBOOK.md#compiled-model-cache).

- CPU and GPU: each blob holds its weights. The backend drops the plugin `CACHE_DIR` and uses `CACHE_MODE=OPTIMIZE_SPEED`.
- NPU: weightless blobs plus one shared weights file.
- One directory can hold blobs for different models and compilation settings.
- Compatible prefill and decode graphs share one blob and manifest. A graph with different ports or incompatible shapes gets an exact entry instead.
- An interrupted export is not a cache hit. Wait for the `model cache WROTE` message and for the workload to complete before you stop the first run.

The rest of this section covers CPU and GPU.

Cache-only mode (`GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1`):

- Allocates backend address space without filling weight pages. On Windows, this also uses system commit capacity. The model-buffer size in the loader log is this virtual size.
- Weight uploads only record the source identity. They do not read or requantize the weights.
- Skips graph conversion and compilation. Runtime buffers are still allocated and populated normally.
- Fails with an error for a missing or incompatible graph, instead of compiling with absent weights.
- Uses the settings of the current process. A different workload can still require another graph: populate it first without cache-only mode.

Settings that must stay exactly the same between the runs, including set versus unset. A different value selects another cache entry, and cache-only mode then fails. Source: `cache_settings[]` in `model-cache.cpp`.

- `GGML_OPENVINO_GPU_CONFIG`, `GGML_OPENVINO_CPU_CONFIG`, `GGML_OPENVINO_REQUANT_KQUANT`, `GGML_OPENVINO_EXACT_ZERO_POINT`, `GGML_OPENVINO_NATIVE_SOFTPLUS`, `GGML_OPENVINO_MANUAL_GQA_ATTN`
- `GGML_OPENVINO_STATEFUL_EXECUTION`, `GGML_OPENVINO_DISABLE_KV_STATE_RELAYOUT`, `GGML_OPENVINO_KV_SCATTER_ELEMENTS`
- `GGML_OPENVINO_GDN_NATIVE_STATE`, `GGML_OPENVINO_GDN_DECOMPOSE`, `GGML_OPENVINO_GDN_DECOMPOSE_CHUNK`
- `GGML_OPENVINO_REDUCE_COMPILE_MEM`, `GGML_OPENVINO_MEMORY_OPTIMIZE`, `GGML_OPENVINO_DISABLE_SHAPE_FROM_MASK`
- `GGML_OPENVINO_DISABLE_ELTWISE_RANK_ALIGN`, `GGML_OPENVINO_DEBUG_NODE`
- `GGML_OPENVINO_ENABLE_KV_4D` and `GGML_OPENVINO_ROPE_SINCOS` (their effective values).
- `GGML_OPENVINO_PROFILING`: only whether it is `2` or more.
- On GPU, also `GGML_OPENVINO_MOE_OP=0` if used.
- `GGML_OPENVINO_DISABLE_FUSED_RECURRENCE`: not part of the cache key, but `1` makes the backend reject the replay cache stores. The graph is then split, and cache-only mode does not support split graphs.

Settings that can differ:

- `GGML_OPENVINO_COMPILE_MEM_SPILL` and `GGML_OPENVINO_COMPILE_MEM_SPILL_DIR`: optional on the first run and ignored in cache-only mode. Host-weight release is disabled in cache-only mode.
- `GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS`: changes only the output bindings.
- `GGML_OPENVINO_KV_SLICE`: a runtime binding option for dynamic graphs. The same dynamic compiled graph accepts full-capacity and live-prefix attention K/V tensors. Eligibility: [KV cache binding](#kv-cache-binding).

Cache entries:

- The fingerprint uses the dynamic graph's topology, ports, model parameters, weights, settings and OpenVINO version.
- Changing only the dynamic token or KV sizes does not require a new entry.
- Exception: a model with one KV head whose first graph has one token. That graph gets its own entry, and a longer prompt converts it again.
- MTP draft graphs: a change of the active slot subset reuses the same compiled draft model. See [Compiled models and the cache](MTP-SAMPLING-GRAPH.md#compiled-models-and-the-cache).

### Restrictions

- Cache-only mode requires Linux or Windows and mmap loading (`--load-mode mmap`, or the default when all selected devices support mmap). Do not use tensor validation or mlock when trying to avoid weight reads.
- On Windows, the backend commits virtual memory for its buffers without touching weight pages. Large models can still reach the system commit limit.
- The model must execute entirely on OpenVINO, with dynamic CPU or GPU graphs and in-process caching enabled. Static (NPU) execution and CPU fallback are not supported in cache-only mode.
- GGUF metadata, tokenizer data, tensor descriptors and graph construction are still needed. The llama.cpp loader is unchanged: depending on its prefetch settings, it may request pages with `MAP_POPULATE` or read-ahead on Linux, or `PrefetchVirtualMemory` on Windows. Non-mmap loading also reads the payload before the backend sees it.
- Cache entries are identified by file identity, size, modification and change timestamps, tensor offsets, graph structure, settings and OpenVINO version. Linux uses device and inode; Windows uses volume serial and file index. Replacing, copying or modifying a GGUF model file invalidates its entries. This avoids reading weight bytes and ties the cache to the local source files. Keep those files unchanged throughout loading and inference.
- Small weights that the loader builds in memory (up to 64 MiB, for example the Bonsai 2 Hadamard matrix) have no file identity. A hash of their first and last 4 KiB identifies them.
- Use the same target device and a compatible OpenVINO and plugin installation. The CPU plugin cannot import MoE graphs with `GatherMatmul` ops. The backend writes no blob for them, and cache-only mode fails for MoE models on CPU. GPU MoE and CPU dense graph imports were tested.
- Blobs contain weights and can approach the model size for each compiled graph. Import still reads those blobs and initializes the device.

## KV cache binding

This section covers how four variables bind the attention KV cache. Their table rows are in [Switches for default optimizations](OpenVINO-ENV-VARS.md#switches-for-default-optimizations).

- `GGML_OPENVINO_ENABLE_KV_4D`: native stateless in-place attention updates on GPU.
- `GGML_OPENVINO_KV_SLICE`: binding switch on dynamic CPU and GPU; base of the compiled KV windows on static NPU.
- `GGML_OPENVINO_GPU_KV_ROUND_UP`: attended-width rounding on dynamic stateless GPU.
- `GGML_OPENVINO_NPU_BLOB_PREBUILD`: one decode graph for each KV window on static NPU.

`GGML_OPENVINO_ENABLE_KV_4D`:

- Binds the KV cache as `[1, ctx, n_heads_kv, head_size]`, so the GPU plugin can update and read it in place.
- Uses the upstream stateless in-place attention KV update pattern where eligible. It binds full-capacity cache tensors and lets the GPU fusion expose the live prefix to attention.
- Unset: on with OpenVINO 2026.5 or later, off with older versions (much slower there). `0` turns it off. `1` turns it on with older OpenVINO versions.
- The current eligibility covers one physical stream, including unified KV. It also needs a dynamic, stateless graph that is not split. `-fa off` and soft-capped attention (gemma-2) keep the full-cache layout.
- Explicit split multi-slot KV keeps the full-cache path and can be much slower, even with only one active slot.
- It does not change recurrent cache handling.
- Use `--kv-unified` for multi-slot OV GPU serving. Unified KV enables this in-place attention update.
- With OpenVINO 2026.5, `GGML_OPENVINO_ENABLE_KV_4D=0` can stop a process that runs two models on the GPU at the same time (`CL_OUT_OF_RESOURCES`).

`GGML_OPENVINO_KV_SLICE` on dynamic CPU and GPU:

- Eligible root: a contiguous ordinary attention K/V root with one allocated stream, one active sequence at offset zero, and no sliding-window attention. For it, the backend binds a view of the allocation sized to the attended prefix, and sizes the KQ masks to match.
- Recurrent convolution/GDN caches and their rollback snapshots always keep their full stored row bank. Sliding-window attention and other layouts use the full binding.
- The 4-D in-place attention path takes precedence. It binds the full allocation first and exposes the attended prefix inside the graph.
- Dynamic compiled blobs can accept either eligible binding, so the value can differ between cache population and cache-only runs.

`GGML_OPENVINO_KV_SLICE` and `GGML_OPENVINO_NPU_BLOB_PREBUILD` on static NPU:

- `GGML_OPENVINO_KV_SLICE` selects the base of the compiled KV windows. `1` means base 1024; an explicit multiple of 256 changes it. `0` turns the windows off. With `0`, `llama-bench -d` fails on the NPU.
- The window is the smallest `base * 2^k` that covers the attended length, capped by the context.
- The prefill graph is compiled at the window that covers the attended length. A loaded prefill graph of a larger window also serves a shorter prompt. With `GGML_OPENVINO_NPU_KV_ON_DEMAND=1`, only the exact window serves it.
- `GGML_OPENVINO_NPU_BLOB_PREBUILD=1`: decode attends the smallest window that covers the next position, with one decode graph for each window. The prefill windows are aligned to them. Every decode window is built, or read from the cache, on the first call.
- With `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, the first prompt also writes (or reads) the prefill graph of every window. Only the prefill graph in use stays loaded, unless `GGML_OPENVINO_SELF_CONTAINED_MMAP=1` or `GGML_OPENVINO_NPU_KV_ON_DEMAND=1` keeps them all loaded.
- `GGML_OPENVINO_NPU_BLOB_PREBUILD=0`, or `GGML_OPENVINO_KV_SLICE=0`: one decode graph attends the whole context, and prefill graphs are built on first use.
- Use the same values of both variables in the run that writes the cache and in the runs that read it.

`GGML_OPENVINO_GPU_KV_ROUND_UP` on dynamic stateless GPU:

- Controls the attended width separately from prefix binding.
- `0`: the decoder uses the GGML mask width. Ordinary GGML attention KV already pads it in steps of 256 rows.
- `1` (default): power-of-two windows when the graph input has more than 16 tokens, and coarser aligned steps for smaller batches. The step starts at 256 rows and doubles whenever the width reaches eight times the current step.
- Example: at 33,024 GGML rows, the added rounding can expand attention to 40,960 rows for decode or 65,536 for a larger prefill input, subject to the context cap.
- Added mask columns contain negative infinity.

## KV-only prefill

On the static path (NPU, or any device with `GGML_OPENVINO_FORCE_STATIC=1`), models whose tail layers read the KV cache of an earlier layer (Gemma 3n/4 E-series) get a KV-only prefill by default.

- The static prefill graph is compiled with only the KV-cache writes as outputs (`openvino/pass/keep_cache_results.cpp`).
- Everything that only feeds the logits is dropped from that graph: every KV-shared layer, plus the LM head.
- When the batch needs logits, the decode graph runs once on the output token. It rewrites the KV rows of that token and computes the dropped layers against the complete cache.
- With decode KV windows (`GGML_OPENVINO_NPU_BLOB_PREBUILD=1`), the output step runs the decode graph of the window that covers the output token.
- It is used only when attention ops of the graph share a KV cache tensor and the graph has no recurrent state.
- The first call of a graph decides. A first call with more than one output token uses the full prefill for that graph.
- If a later batch needs more than one output token, or the output step fails, the backend logs a warning and uses the full prefill from then on.
- `GGML_OPENVINO_KV_ONLY_PREFILL=0` turns it off.

## NPU host gather

`GGML_OPENVINO_NPU_HOST_GATHER` (NPU only, on by default; `0` turns it off) gathers the rows of large host-resident embedding tables on the host.

- Applies to tables of at least 64 MiB in host memory with raw GGUF rows: a CPU buffer, or an OpenVINO buffer with `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` set.
- The static graph gets the gathered rows through a `ggml_host_rows_<node>` input instead of an OpenVINO `Gather` over the table.
- Without it, NPUW lifts the table to a function input. Gathering from an input that large costs about as much as streaming the whole table on every call.
- A table used only for such lookups (the Gemma 3n/4 per-layer embedding table) is not converted or bound to the NPU at all.

## Qwen MTP

The OpenVINO backend translates Qwen recurrent replay for complete dynamic stateless GPU graphs and supports stable MTP sampling. Commands: [Speculative decoding](COOKBOOK.md#speculative-decoding).

Requirements:

- Dynamic stateless GPU execution. OpenVINO replay requires it.
- A GGUF model file that contains MTP weights.
- For several slots, the unified KV cache (`--kv-unified`) is the recommended layout. See [KV cache binding](#kv-cache-binding).

`q4_asym64_all` requantization (recommended for Qwen3.6-35B-A3B Q4_K_M):

- Converts Q4_K, Q5_K, Q6_K, Q8_0, Q5_1 and Q5_0 weights, including dense Q8_0 projections, to asymmetric INT4 with group size 64.
- `token_embd.weight` and `output.weight` keep symmetric channel-wise INT8.
- Q8_0, Q5_1 and Q5_0 rows whose width is not divisible by 64 also use channel-wise INT8.
- Follows the primary/backup precision scheme of [NNCF](https://github.com/openvinotoolkit/nncf) `INT4_ASYM` with `ratio=1.0`, `group_size=64` and `backup_mode=INT8_SYM` for these supported source types.
- Requantizes the GGUF values, not the original floating-point model. Floating-point weights stay unchanged.

Limitations:

- Cache-only MTP serving requires the separate OpenVINO dynamic output-binding fix ([openvino#39354](https://github.com/openvinotoolkit/openvino/pull/39354)). Removing the recurrent cache Results does not remove that independent trigger in imported MTP graphs. The fix is on the OpenVINO master branch. It is not in a release yet.

Implementation details:

- Buffer ownership, replay cache writeback through `Assign` sinks, and the GPU replay fusion: [Replay graph contract](OPENVINO-RECURRENT-CACHE.md#replay-graph-contract).
- In-place attention KV update (`GGML_OPENVINO_ENABLE_KV_4D`) and `GGML_OPENVINO_KV_SLICE`: [KV cache binding](#kv-cache-binding).
- MTP sampling across active slots: [MTP-SAMPLING-GRAPH.md](MTP-SAMPLING-GRAPH.md).

## Multimodal

Image input is experimental. Commands: [Image input](COOKBOOK.md#image-input).

- Qwen3.5, Qwen3-VL and Gemma4 E2B image input runs on OpenVINO CPU and GPU with their matching projectors.
- Four-slot serving was validated with unified and split KV.
- Qwen3.5 reuses its vision graph across image resolutions. Gemma4 uses resolution-specific encoder graphs.

Limitations:

- NPU: work in progress. Image input fails because of dynamic shapes.
- Gemma4 audio is not enabled. Preprocessing and Conformer still need dynamic length/block handling, runtime padding and view/state offsets, and cross-length compiled-model reuse.
- The small preprocessing graph has no weights. It takes the naive path, which compiles it on every call.

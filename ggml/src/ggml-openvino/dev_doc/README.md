# OpenVINO backend developer documentation

These pages cover the internals of the OpenVINO backend on CPU, GPU and NPU, and the options for development and debugging. Build steps, device selection, validated models and the user-facing environment variables are in [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md).

| Document | Content |
|---|---|
| This page | Qwen MTP, compiled model cache, KV-only prefill, NPU host gather, multimodal input |
| [OpenVINO-ENV-VARS.md](OpenVINO-ENV-VARS.md) | Debug output, switches for default optimizations, experimental options, memory optimization, plugin properties, older variable names |
| [OPENVINO-RECURRENT-CACHE.md](OPENVINO-RECURRENT-CACHE.md) | Qwen recurrent cache on GPU: buffer ownership, replay graph contract, attention KV layout, source map |
| [MTP-SAMPLING-GRAPH.md](MTP-SAMPLING-GRAPH.md) | Multi-slot MTP draft graph: sampler behavior, graph layout, active slots, runtime row selection, compiled-model reuse |

Contents of this page:

- [Qwen MTP](#qwen-mtp)
- [Compiled model cache](#compiled-model-cache)
- [KV-only prefill](#kv-only-prefill)
- [NPU host gather](#npu-host-gather)
- [Multimodal](#multimodal)

## Qwen MTP

The OpenVINO backend translates Qwen recurrent replay for complete dynamic stateless GPU graphs and supports stable MTP sampling.

Requirements:

- Dynamic stateless GPU execution. OpenVINO replay requires it.
- A GGUF model file that contains MTP weights.

Options:

- MTP: `--spec-type draft-mtp --spec-draft-n-max 2`.
- Parallel execution: `-np` and `--kv-unified`. Unified KV cache is the recommended layout for multi-slot GPU execution. See [Attention KV layout](OPENVINO-RECURRENT-CACHE.md#attention-kv-layout).

Recommended setup for Qwen3.6-35B-A3B Q4_K_M:

- Device: GPU.
- `GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all`.
- `GGML_OPENVINO_KV_SLICE` at its default (`1`). See [Attention KV layout](OPENVINO-RECURRENT-CACHE.md#attention-kv-layout) for eligibility.

`q4_asym64_all` requantization:

- Converts Q4_K, Q5_K, Q6_K, Q8_0, Q5_1 and Q5_0 weights, including dense Q8_0 projections, to asymmetric INT4 with group size 64.
- `token_embd.weight` and `output.weight` keep symmetric channel-wise INT8.
- Q8_0, Q5_1 and Q5_0 rows whose width is not divisible by 64 also use channel-wise INT8.
- Follows the primary/backup precision scheme of [NNCF](https://github.com/openvinotoolkit/nncf) `INT4_ASYM` with `ratio=1.0`, `group_size=64` and `backup_mode=INT8_SYM` for these supported source types.
- Requantizes the GGUF values, not the original floating-point model. Floating-point weights stay unchanged.

Limitations:

- Cache-only MTP serving requires the separate OpenVINO dynamic output-binding fix ([openvino#39354](https://github.com/openvinotoolkit/openvino/pull/39354)). Removing the recurrent cache Results does not remove that independent trigger in imported MTP graphs.

Implementation details:

- Buffer ownership, replay cache writeback through `Assign` sinks, and the GPU replay fusion: [Replay graph contract](OPENVINO-RECURRENT-CACHE.md#replay-graph-contract).
- In-place attention KV update (`GGML_OPENVINO_ENABLE_KV_4D`) and `GGML_OPENVINO_KV_SLICE`: [Attention KV layout](OPENVINO-RECURRENT-CACHE.md#attention-kv-layout).
- MTP sampling across active slots: [MTP-SAMPLING-GRAPH.md](MTP-SAMPLING-GRAPH.md).

## Compiled model cache

`GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` exports compiled CPU and GPU graphs with their weights.

- It bypasses the plugin-level `GGML_OPENVINO_CACHE_DIR` and uses `OPTIMIZE_SPEED`, so weightless caching is disabled.
- One directory can hold blobs for different models and compilation settings.

1. Run each intended workload once to export its dynamic graph:

   ```sh
   GGML_OPENVINO_DEVICE=GPU \
   GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all \
   GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=/path/to/qwen-cache \
   ./build/ReleaseOV/bin/llama-bench -m /path/to/model.gguf -r 1
   ```

   - `GGML_OPENVINO_SPILL_DIR` remains optional for this first run.
   - Wait for the `model cache WROTE` message and for the workload to complete before stopping it. Interrupted exports are not cache hits.
   - Compatible prefill and decode graphs share one blob and manifest. A graph with different ports or incompatible shapes gets an exact entry instead.

2. On later runs, supply the same compilation settings and set `GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1`:

   ```sh
   GGML_OPENVINO_DEVICE=GPU \
   GGML_OPENVINO_REQUANT_KQUANT=q4_asym64_all \
   GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR=/path/to/qwen-cache \
   GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1 \
   ./build/ReleaseOV/bin/llama-bench -m /path/to/model.gguf -r 1
   ```

Cache-only mode:

- Allocates backend address space without filling weight pages. On Windows, this also uses system commit capacity. The model-buffer size in the loader log is this virtual size.
- Weight uploads only record the source identity. They do not read or requantize the weights.
- Skips graph conversion and compilation. Runtime buffers are still allocated and populated normally.
- Fails with an error for a missing or incompatible graph, instead of compiling with absent weights.
- Uses the settings of the current process. A different workload can still require another graph: populate it first without cache-only mode.

Settings that must stay exactly the same between the runs, including set versus unset. A different value selects another cache entry, and cache-only mode then fails:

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

- `GGML_OPENVINO_SPILL_DIR`: optional on the first run and ignored in cache-only mode. Host-weight release is disabled in cache-only mode.
- `GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS`: changes only the output bindings.
- `GGML_OPENVINO_KV_SLICE`: a runtime binding option for dynamic graphs. The same dynamic compiled graph accepts full-capacity and live-prefix attention K/V tensors. Eligibility: [Attention KV layout](OPENVINO-RECURRENT-CACHE.md#attention-kv-layout).

Cache entries:

- The fingerprint uses the dynamic graph's topology, ports, model parameters, weights, settings and OpenVINO version.
- Changing only the dynamic token or KV sizes does not require a new entry.
- MTP draft graphs: a change of the active slot subset reuses the same compiled draft model. See [Compiled models and the cache](MTP-SAMPLING-GRAPH.md#compiled-models-and-the-cache).

### Restrictions

- Cache-only mode requires Linux or Windows and mmap loading (`--load-mode mmap`, or the default when all selected devices support mmap). Do not use tensor validation or mlock when trying to avoid weight reads.
- On Windows, the backend commits virtual memory for its buffers without touching weight pages. Large models can still reach the system commit limit.
- The model must execute entirely on OpenVINO, with dynamic CPU or GPU graphs and in-process caching enabled. Static (NPU) execution and CPU fallback are not supported in cache-only mode.
- GGUF metadata, tokenizer data, tensor descriptors and graph construction are still needed. The llama.cpp loader is unchanged: depending on its prefetch settings, it may request pages with `MAP_POPULATE` or read-ahead on Linux, or `PrefetchVirtualMemory` on Windows. Non-mmap loading also reads the payload before the backend sees it.
- Cache entries are identified by file identity, size, modification and change timestamps, tensor offsets, graph structure, settings and OpenVINO version. Linux uses device and inode; Windows uses volume serial and file index. Replacing, copying or modifying a GGUF model file invalidates its entries. This avoids reading weight bytes and ties the cache to the local source files. Keep those files unchanged throughout loading and inference.
- Use the same target device and a compatible OpenVINO and plugin installation. Import support depends on the plugin: the tested CPU plugin cannot import MoE graphs that contain `GatherMatmulCompressed`. GPU MoE and CPU dense graph imports were tested.
- Blobs contain weights and can approach the model size for each compiled graph. Import still reads those blobs and initializes the device.

## KV-only prefill

On the static path (NPU, or any device with `GGML_OPENVINO_FORCE_STATIC=1`), models whose tail layers read the KV cache of an earlier layer (Gemma 3n/4 E-series) get a KV-only prefill by default.

- The static prefill graph is compiled with only the KV-cache writes as outputs (`openvino/pass/keep_cache_results.cpp`).
- Everything that only feeds the logits is dropped from that graph: every KV-shared layer, plus the LM head.
- When the batch needs logits, the decode graph runs once on the output token. It rewrites the KV rows of that token and computes the dropped layers against the complete cache.
- It is used only when attention ops of the graph share a KV cache tensor and the graph has no recurrent state.
- If a batch needs more than one output token, or the output step fails, the backend logs a warning and uses the full prefill from then on.

Environment variables:

- `GGML_OPENVINO_KV_ONLY_PREFILL=0` turns it off.

## NPU host gather

`GGML_OPENVINO_NPU_HOST_GATHER` (NPU only, on by default; `0` turns it off) gathers the rows of large host-resident embedding tables on the host.

- Applies to tables of at least 64 MiB with raw GGUF data.
- The static graph gets the gathered rows through a `ggml_host_rows_<node>` input instead of an OpenVINO `Gather` over the table.
- Without it, NPUW lifts the table to a function input. Gathering from an input that large costs about as much as streaming the whole table on every call.
- A table used only for such lookups (the Gemma 3n/4 per-layer embedding table) is not converted or bound to the NPU at all.

## Multimodal

Image input is experimental.

- Qwen3.5 and Gemma4 E2B image input runs on OpenVINO CPU and GPU with their matching projectors.
- Four-slot serving was validated with unified and split KV.
- Qwen3.5 reuses its vision graph across image resolutions. Gemma4 uses resolution-specific encoder graphs.

Limitations:

- NPU: work in progress. Image input fails because of dynamic shapes.
- Gemma4 audio is not enabled. Preprocessing and Conformer still need dynamic length/block handling, runtime padding and view/state offsets, and cross-length compiled-model reuse.
- The small weightless preprocessing graph runs uncached because of the node-count heuristic of the naive path.

Gemma4 E2B image input on GPU or CPU:

```bash
# Gemma4 E2B image input on GPU (or CPU). The chat template of the model needs --jinja.
# The projector (mmproj) file is in the same Hugging Face repository as the model.
# The model writes its reasoning before the answer.
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-mtmd-cli -m google_gemma-4-E2B-it-Q4_K_M.gguf \
    --mmproj mmproj-google_gemma-4-E2B-it-f16.gguf --jinja -c 4096 \
    --image cat.jpg -p "What animal is in this image?"
```

Qwen3-VL-4B image input on GPU:

```bash
# Qwen3-VL-4B image input on GPU. Model and projector: https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF
# -ub 128 keeps the image prefill within the memory of a 16 GB system (or use --image-max-tokens 256).
export GGML_OPENVINO_DEVICE=GPU
./build/ReleaseOV/bin/llama-mtmd-cli -m Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
    --mmproj mmproj-F16.gguf --jinja -c 4096 -ub 128 \
    --image tools/mtmd/test-1.jpeg -p "Describe this image in one sentence."
```

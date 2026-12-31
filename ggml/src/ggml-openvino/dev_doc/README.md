# OpenVINO backend developer documentation

This page covers the internals of the OpenVINO backend on CPU, GPU and NPU. It is for contributors. The terms are in the [Glossary](#glossary).

| Document | What it holds |
|---|---|
| [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md) | Quick start, devices, precisions, validated models, user variables, known limitations |
| [COOKBOOK.md](COOKBOOK.md) | Commands and scripts for each task: build, Docker, devices, cache, memory, MoE, speculative decoding, profiling |
| [OpenVINO-ENV-VARS.md](OpenVINO-ENV-VARS.md) | Developer variables: debug output, optimization switches, experimental options, memory, plugin properties |
| [QWEN-MTP.md](QWEN-MTP.md) | Qwen MTP and recurrent replay: buffer ownership, compact cache transport, paired GDN replay, multi-slot draft sampling |

Contents:

- [How the backend works](#how-the-backend-works)
- [Where to change what](#where-to-change-what)
- [Source layout](#source-layout)
- [Weight layouts](#weight-layouts)
  - [MXFP4 expert weights](#mxfp4-expert-weights)
- [Compiled model cache](#compiled-model-cache)
- [KV cache binding](#kv-cache-binding)
- [Split graphs (CPU layers)](#split-graphs-cpu-layers)
- [Static (NPU) path](#static-npu-path)
  - [Cacheless graphs on the NPU](#cacheless-graphs-on-the-npu)
  - [KV-only prefill](#kv-only-prefill)
  - [NPU host gather](#npu-host-gather)
- [Multimodal](#multimodal)
- [Reading graph dumps](#reading-graph-dumps)
- [Glossary](#glossary)

## How the backend works

The scheduler sends each `ggml_cgraph` to the OpenVINO backend. The diagram shows the dynamic path (CPU, GPU).

```text
ggml_cgraph (ops accepted by supports_op, ggml-openvino.cpp)
  |
ov_graph_compute()                                         utils.cpp
  |  get_compute_graph(): drop non-COMPUTE branches, keep pure top-k
  +-- static (NPU, FORCE_STATIC) -> ov_graph_compute_static()
  +-- dynamic (CPU, GPU) --------> ov_graph_compute_dynamic()
        |  is_naive() -> naive_compute(): convert and compile on every call
        |  graph_key hit -> reuse decoder + infer request ------------------+
        v                                                                   |
GgmlOvDecoder: inputs, weights, KV cache, dims             ggml-decoder.cpp |
        |  shared compiled model hit -> new infer request ------------------+
        |  cache dir + fingerprint hit -> core.import_model() --------------+
        v                                                                   |
FrontEnd::convert() -> TranslateSession                    openvino/        |
        |  translate_graph(): op_table.cpp -> op/*.cpp                      |
        |  apply_transformations(): pass_registry/{common,cpu,gpu,npu}.cpp  |
        v                                                                   |
core.compile_model() -> export blob + manifest             utils.cpp        |
        v                                                                   |
ov::InferRequest <----------------------------------------------------------+
        |  bind ggml buffers as tensors (USM on GPU)
infer() -> recurrent cache rows on the host (CPU) -> ggml tensors
```

- `ggml_backend_openvino_device_supports_op()` decides which ops the scheduler gives to the backend. See [Where to change what](#where-to-change-what). On the CPU and the GPU, it rejects the ops of weights that llama.cpp keeps on the CPU: [Split graphs](#split-graphs-cpu-layers).
- `get_compute_graph()` drops the nodes without the COMPUTE flag. On the dynamic stateless path, it keeps the pure top-k sampling branches. See [Stable multi-slot draft sampling](QWEN-MTP.md#stable-multi-slot-draft-sampling).
- `ggml_openvino_is_static()` selects the static path: the NPU, or any device with `GGML_OPENVINO_FORCE_STATIC=1`.
- `is_naive()` is true for graphs without weights, for example `test-backend-ops` graphs and the `-sm tensor` reductions, and for graphs with fewer than 20 ops. On the dynamic path, a small graph with a weight matmul (a `-sm tensor` part of a layer) uses the model path. `naive_compute()` translates them op by op and compiles them on every call.
- `graph_key` is the key of the cache of each backend context. A hit reuses the decoder and the infer request. See [In-process caches](#in-process-caches).
- `GgmlOvDecoder` walks the graph. It finds the inputs, outputs, weights and KV cache, and the dynamic dimensions.
- The shared compiled-model cache serves all backend contexts of the process. A hit creates a new infer request from the compiled model.
- With `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, a matching fingerprint imports the blob instead of converting and compiling the graph. See [Compiled model cache](#compiled-model-cache).
- `FrontEnd::convert()` runs a `TranslateSession`, which builds an `ov::Model`. `translate_graph()` calls one translator for each node, then `apply_transformations()` runs the pass pipeline of the device.
- `core.compile_model()` compiles the model. With a cache directory, the backend exports the blob and its manifest.
- The backend binds the ggml buffers as input and output tensors. On the GPU (stateless), the KV and recurrent cache buffers (`cache_*`) and the MTP feature buffers are USM device allocations, which the plugin uses in place. Weight and compute buffers stay in host memory; the GPU plugin keeps its own device copy of the weights. Small host inputs (up to 4 MiB) go through USM host staging tensors.
- The model reads and returns only the active rows of the recurrent caches. On the GPU, the plugin writes them to the ggml banks. On the CPU, and on the GPU when the banks have no remote binding, the backend copies them back after `infer()`. See [Replay graph contract](QWEN-MTP.md#replay-graph-contract).
- The static path follows the same stages, except the shared compiled-model cache: each backend context keeps its own static models. It compiles a prefill model with a fixed chunk (`GGML_OPENVINO_PREFILL_CHUNK_SIZE`) and one or more decode models. A cacheless graph (BERT-style embedding and reranking models) has no decode model; its chunk is its token count. See [KV cache binding](#kv-cache-binding), [Cacheless graphs on the NPU](#cacheless-graphs-on-the-npu) and [KV-only prefill](#kv-only-prefill).

## Where to change what

The table names the files for common changes. Paths are relative to `ggml/src/ggml-openvino/`.

| Change | Where |
|---|---|
| Add a GGML op | `openvino/op/<op>.cpp`, `openvino/op_table.h`, `openvino/op_table.cpp`; case checks in `ggml-openvino.cpp` |
| Work around a plugin defect on one device | `openvino/pass_registry/<device>.cpp` |
| Change NPU compile properties | `device/npu_config.cpp` |
| Change a weight layout | `ggml_openvino_get_requant_type()` in `ggml-openvino-extra.cpp`, `ggml-quants.cpp`, `device/npu_quant_policy.cpp` |
| Add an environment variable | `env_vars[]` in `ggml-openvino-extra.cpp`, plus a table row in the docs |
| Add a setting that changes the graph | `cache_settings[]` (`model-cache.cpp`); `ggml_openvino_model_cache_extra_cfg()` or, NPU static, `static_cache_base_extra()` (`utils.cpp`) |
| Change the replay graph | `openvino/op/recurrent_replay_graph.hpp` (the graph), `openvino/recurrent_replay_fusion.cpp` (the recognized ggml groups) |

```cpp
// Add a GGML op
// openvino/op/my_op.cpp: the translator, in namespace ov::frontend::ggml::op
OutputVector translate_my_op(const NodeContext & context) { /* build OpenVINO nodes */ }
// openvino/op_table.h
GGML_OP_CONVERTER(translate_my_op);
// openvino/op_table.cpp, get_supported_ops()
{"GGML_OP_MY_OP", op::translate_my_op},

// Add an environment variable: ggml-openvino-extra.cpp, env_vars[]. Types: STR, ENUM, INT, FLOAT, BOOL.
{"GGML_OPENVINO_MY_SWITCH", env_type::BOOL},
```

Notes:

- `ggml_backend_openvino_device_supports_op_impl()` accepts every op that `get_supported_ops()` maps. Add a check there for the cases that the translator does not handle. The check returns a reason, which `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1` logs. `GGML_OPENVINO_LOG_SUPPORTS_OP` counts the accepted and rejected ops.
- A device workaround names the plugin defect that it covers. Keep its opt-out variable next to its registration in `pass_registry/<device>.cpp`. `openvino/pass_registry/pipeline.h` states this rule and the pass order.
- NPU compile properties are not passes. `device/npu_config.cpp` builds them.
- The backend checks the value of each variable in `env_vars[]` at start. Another `GGML_OPENVINO_*` name gives a warning. Document a user variable in [OPENVINO.md](../../../../docs/backend/OPENVINO.md#configuration) and a developer variable in [OpenVINO-ENV-VARS.md](OpenVINO-ENV-VARS.md).
- A setting that changes the converted or compiled graph must be part of the cache key. See [Cache key](#cache-key).
- A GPU plugin with the replay fusion pass matches the replay graph. After a change of that graph, check with such a plugin that the fusion still works: [Testing and profiling](QWEN-MTP.md#testing-and-profiling).

## Source layout

Backend files, relative to `ggml/src/ggml-openvino/`:

| File | Content |
|---|---|
| `CMakeLists.txt` | Finds OpenVINO (Runtime, Threading) and OpenCL; builds every `*.cpp` file of the tree |
| `ggml-openvino.cpp` | Backend, device and buffer interfaces; op support checks, including the replay op checks |
| `ggml-openvino-extra.cpp` | Variable registry (`env_vars[]`), value checks, device selection, requant policy, KV window helpers |
| `ggml-decoder.cpp` | `GgmlOvDecoder`: finds inputs, weights and KV cache; dynamic dimensions, control inputs, output names, `cgraph_ov.txt` |
| `utils.cpp` | `ov_graph_compute()`: compute-branch filtering, static, dynamic and naive paths, compiled reuse, binding, recurrent row moves and writeback |
| `ggml-openvino-file*.cpp` | Model file reads (Linux, Windows) that restore released host weights (`GGML_OPENVINO_RELEASE_WEIGHTS`) |
| `model-cache.cpp` | Compiled model cache on disk: fingerprint, `cache_settings[]`, manifest, NPU weights file, source file identity |
| `ggml-quants.cpp` | Extraction and requantization of the GGUF weights |
| `device/npu_config.cpp` | NPU plugin properties: prefill, decode, GDN and MoE compile configs |
| `device/npu_quant_policy.cpp` | NPU weight layouts and the token embedding layout |
| `openvino/frontend.cpp` | `FrontEnd::convert()`: runs a `TranslateSession` with the op table |
| `openvino/input_model.cpp` | `InputModel`: gives the decoder to the frontend |
| `openvino/decoder.h` | `GgmlDecoder`: the decoder interface that the translators read; `GgmlOvDecoder` implements it |
| `openvino/node_context.h` | `NodeContext`: inputs, outputs and op parameters of one node, for a translator |
| `openvino/op_table.cpp` | `get_supported_ops()`: GGML op name to translator |
| `openvino/translate_session.cpp` | Model construction, sampling aliases, and selection of compact cache Results |
| `openvino/recurrent_replay_fusion.cpp` | GGML replay group recognition and active-row graph translation |
| `openvino/recurrent_state_rows.cpp` | Active-row translation for ordinary convolution history and GDN state |
| `openvino/paged_gdn_fusion.cpp` | Plain GDN on `PagedGatedDeltaNet` with direct state-table writes |
| `openvino/utils.cpp` | Helpers for the translators: view inputs, KQ masks, RoPE sin/cos, compressed row gather |
| `openvino/op/` | GGML op translators. `recurrent_replay_graph.hpp` builds the convolution and GDN replay graphs. |
| `openvino/pass/` | OpenVINO graph passes, for example `keep_cache_results.cpp` for the KV-only prefill |
| `openvino/pass_registry/pipeline.h` | Pass pipeline order: common passes, device passes, execution passes |
| `openvino/pass_registry/common.cpp` | Passes for every device, and the execution passes (stateful KV, static shapes) |
| `openvino/pass_registry/{cpu,gpu,npu}.cpp` | Passes and plugin workarounds for one device |

Local copies of internal OpenVINO declarations. The linked OpenVINO runtime provides the implementation. Keep each class layout in sync with the OpenVINO file (paths in the [OpenVINO repository](https://github.com/openvinotoolkit/openvino); `<tf>` is `src/common/transformations/include`):

| Backend file | OpenVINO file |
|---|---|
| `openvino/op/gather_matmul.hpp` | `<tf>/ov_ops/gather_matmul.hpp` |
| `openvino/op/gather_matmul_compressed.hpp` | `<tf>/ov_ops/gather_matmul_compressed.hpp` |
| `openvino/op/moe_compressed.hpp` | `src/core/dev_api/openvino/op/moe.hpp`, `<tf>/ov_ops/moe_compressed.hpp` |
| `openvino/op/selective_ssm.hpp` | `src/core/dev_api/openvino/op/selective_ssm.hpp` |
| `openvino/op/gated_delta_net.hpp` | `src/core/dev_api/openvino/op/gated_delta_net.hpp` |
| `openvino/op/paged_gated_delta_net.hpp` | `src/core/dev_api/openvino/op/paged_gated_delta_net.hpp` |
| `openvino/aligned_buffer.hpp` | `src/core/dev_api/openvino/runtime/aligned_buffer.hpp`, `src/core/dev_api/openvino/runtime/shared_buffer.hpp` |
| `openvino/pass/mark_dequantization_subgraph.h` | `<tf>/transformations/low_precision/mark_dequantization_subgraph.hpp` |
| `openvino/pass/mark_decompression_convert_constant_folding.h` | `<tf>/transformations/fp16_compression/mark_decompression_convert_constant_folding.hpp` |
| `openvino/rt_info/weightless_caching_attributes.hpp` | `src/core/dev_api/openvino/core/rt_info/weightless_caching_attributes.hpp` |

The backend uses two six-input `GatedDeltaNet` nodes for scalar-gated replay. A GPU plugin with the replay fusion pass runs them as one kernel. See [Paired GDN replay](QWEN-MTP.md#paired-gdn-replay).

## Weight layouts

The backend extracts or requantizes each quantized GGUF tensor when it builds the weight constants. The policy is `ggml_openvino_get_requant_type()` in `ggml-openvino-extra.cpp`, and `device/npu_quant_policy.cpp` on the NPU. The extraction is in `ggml-quants.cpp`.

All devices:

- `FP16` and `BF16` tensors are used as they are.
- A quantized token embedding (`token_embd.weight`) and output weight (`output.weight`) are converted to `Q8_0_C`, except `Q2_0`. On GPU `Q5_0`, `Q5_1` and `Q8_0` keep their layout by default. `q4_asym64_all` selects `Q8_0_C` for `Q8_0`.
- `Q2_0` tensors stay 2-bit, with one scale per 64 weights, also for the token embedding and output weight. A `Q2_0` tensor that stores each scale twice (from a group-128 checkpoint) loads at group 128. On the GPU, the graph unpacks `Q2_0` weights to 4 bits (twice the memory), except ternary group-128 weights, because the GPU plugin's 2-bit matmul fails in multi-token graphs.
- `MXFP4` MoE expert tensors stay packed, with one E8M0 scale per 32 weights, on the CPU and the NPU. On the GPU they are converted to i4, or split into planes with `GGML_OPENVINO_ENABLE_MXFP4_GATHER_MATMUL=1`: see [MXFP4 expert weights](#mxfp4-expert-weights).

CPU and GPU:

- By default, dense `Q4_0`, `Q4_1`, `Q4_K` and `Q8_0` tensors keep their layout. `q4_asym64_all` converts `Q4_K`, `Q5_0` and `Q5_1` to `Q4_1_64` (`Q8_0_C` when the row width is not a multiple of 64) and dense `Q8_0` to `Q8_0_C`. Requantization starts from the GGUF values.
- By default, `Q5_0` and `Q5_1` tensors become 8-bit values with the same scales per 32 weights (`Q5_1` also keeps its zero points).
- `Q5_K` and `Q6_K` tensors are converted to `Q8_0_C`. `GGML_OPENVINO_REQUANT_KQUANT` selects a 4-bit layout instead, or `native`, which keeps 8-bit values with the scales per 32 (`Q5_K`) or 16 (`Q6_K`) weights. Values: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning).
- `Q3_K` tensors keep their values (in [-4, 3], stored as 4-bit) with one scale per 16 weights. `q4_asym64_all` gives `Q4_1_64`.
- `IQ4_NL`, `IQ4_XS`, `IQ3_XXS` and `IQ3_S` tensors are converted to `Q4_1_64` (`Q8_0_C` when the row width is not a multiple of 64). `native` keeps the exact 8-bit values from the lookup tables, with one scale per 32 weights.
- For MoE expert tensors in `Q5_0`, `Q5_1` or `Q8_0`, `q4_asym64` and `q4_asym64_all` give `Q4_1_64`. Row widths that are not multiples of 64 use `Q8_0_C`. The GPU expert rules below take precedence.

GPU:

- `Q4_K`, `Q5_K` and `Q6_K` MoE expert tensors, and `Q4_0` and `Q8_0` ones whose row width is a multiple of 64, are converted to `Q4_1_64`. This lets the GPU plugin use its fused MoE op (`MOECompressed`), which is much faster for prompt processing. `GGML_OPENVINO_REQUANT_KQUANT` does not change this. `GGML_OPENVINO_MOE_OP=0` turns the fused MoE op off.
- Experts without a zero point (`Q5_0` and `Q3_K`, and the `IQ` types with `native`) are not fused: the GPU plugin crashes on them. Prompt processing is much slower. `q4_asym64_all` converts `Q5_0` and `Q3_K` to `Q4_1_64`, which is fused. Do not use it for granitemoe models without `GGML_OPENVINO_MOE_OP=0`: see [Known Limitations](../../../../docs/backend/OPENVINO.md#gpu).
- The gpt-oss MoE block (i4 `MXFP4` experts with biases and `SWIGLU_OAI`) is fused into a `MOECompressed` of type `GEMM2_BIAS_SWIGLU_CLAMP` (`FuseMoeCompressedGptOss`). The op takes one gate_up weight with the gate and up rows interleaved, a copy of the gate and up weights; the pass drops the host pages of the originals at once (`GGML_OPENVINO_RELEASE_WEIGHTS`), so that the copy does not raise the peak host memory. `GGML_OPENVINO_MOE_OP=0` turns it off too.

NPU:

- `ggml_openvino_npu_weight_requant_type()` (`device/npu_quant_policy.cpp`) picks the layout of the other quantized weights, in this order:
  - A tensor with fewer than 16 rows (`ne[1] < 16`, for example the 2-row classifier head of a reranking model) becomes `F16`. The NPU compiler rejects per-channel quantized weights with fewer than 16 output channels.
  - A `Q8_0` tensor becomes `Q8_0_C`, unless `GGML_OPENVINO_NPU_REQUANT_POLICY` is set to a 4-bit layout (`ggml_openvino_npu_keeps_q8_0()`).
  - All other quantized tensors are requantized to `Q4_0_128`, or to `Q4_0_C` when the row width is not a multiple of 128. `GGML_OPENVINO_NPU_REQUANT_POLICY=channel-wise` selects `Q4_0_C` for all of them, and `int8` selects `Q8_0_C`.
- With `GGML_OPENVINO_NPU_HOST_GATHER` (on by default), the host reads the rows of an embedding table of 64 MiB or more from the GGUF file. A table used only for these lookups is not converted. See [NPU host gather](#npu-host-gather).
- For a `Q6_K` token embedding in the NPU graph (a tied output weight, a table under 64 MiB, or with host gather off), `GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT` selects another layout. When it is set, it also applies to a `Q4_K` or `Q5_K` token embedding. A `Q3_K` token embedding uses `q4_0_128` by default. `q4_0_128` gives `q4_0_c` when the row width is not a multiple of 128.
- The validated LLMs use `Q4_K_M` files, and the embedding and reranking models `Q8_0` files.

Layout names:

- `Q8_0_C`: 8-bit, one scale per row.
- `Q4_0_128`: 4-bit, symmetric, one scale per 128 weights.
- `Q4_0_C`: 4-bit, symmetric, one scale per row.
- `Q4_1_64`: 4-bit, asymmetric, one scale and one zero point per 64 weights.

### MXFP4 expert weights

With `GGML_OPENVINO_ENABLE_MXFP4_GATHER_MATMUL=1` (GPU only), MXFP4 expert weights are extracted once during loading into backend-buffer planes: 16 bytes of adjacent F4 pairs and one F32 scale (4 bytes) per 32 weights, with an aligned scale-plane offset. The raw 17-byte blocks are not retained in the regular backend weight buffer. The fallback graph and GPU conversion pass share these planes; the pass only creates Constant views and graph nodes, without allocating or converting weight data.

Non-backend weights and self-contained-blob paths that preserve raw bytes still require separate extracted storage. Source GGUF mappings can also remain mapped; load-time extraction does not unmap those files.

Without it, on the GPU, MXFP4 expert weights are converted to i4 during loading, with one f16 scale per 32 weights (the layout of a symmetric `Q4_0` expert), and run as `GatherMatmulCompressed` (`extract_mxfp4_as_i4_data()`). The 16 evenly spaced i4 levels cannot hold the MXFP4 levels (0, 0.5, 1, 1.5, 2, 3, 4, 6 times the scale), so this is lossy: the i4 step of each block is its largest level divided by the one of 10 candidates (6 to 8 in steps of 0.5, both signs) with the lowest squared error.

On the CPU and the NPU, the backend keeps the raw 17-byte blocks, and `MUL_MAT_ID` decodes the selected experts with lookup tables.

## Compiled model cache

`GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` exports compiled graphs. This section covers the internals. Commands: [Compiled model cache](COOKBOOK.md#compiled-model-cache). Cache-only requirements and the settings that must match between runs: [CPU and GPU](COOKBOOK.md#cpu-and-gpu).

### In-process caches

- Each backend context keeps its decoders and infer requests by `graph_key` (`utils.h`).
- `graph_key` holds the node and leaf counts, the canonical names of the first and last nodes, a hash of all canonical node and leaf names, a hash of the operator parameters that do not change with the batch (`ggml_openvino_n_constant_op_params()`) and of the shapes and allocation IDs of LoRA adapters, and markers: sampler rows, output flags, weight allocation IDs, flat Whisper KV buffers outside the OpenVINO buffer type or in device memory, `flat_kv_cross:<n_kv>` for static flat-KV cross-attention graphs, the shapes of inputs that another graph computes or that the scheduler copies (`split_input_<name>`), and the input shapes of static or unqualified image graphs.
- On the dynamic path, the key omits the token dimension of external embedding inputs that the decoder marks dynamic and of the inputs that come from another part of a split model. A one-token graph of a split model takes the key of the prompt graph. See [Split graphs](#split-graphs-cpu-layers).
- A new value of a constant operator parameter, for example another scale of a LoRA adapter, or another adapter, compiles the model again. The cache keeps at most four models that differ only in these parameters (`max_graphs_other_params`).
- The cache keeps at most 8 static graphs (`max_static_graphs`) and 256 dynamic graphs (`max_dynamic_graphs`), and drops the one that has gone longest unused. An NPU image encoder takes one static graph for each patch grid.
- `graph_key` does not hold the other external inputs. `GGML_OPENVINO_FULL_GRAPH_KEY=1` adds them, for two graphs that could share a key ([In-process graph cache](OpenVINO-ENV-VARS.md#in-process-graph-cache)).
- On a miss, the dynamic path looks up the shared compiled-model cache of the process. Its key is the fingerprint when a cache directory is set, otherwise `compiled_graph_key()`: topology, layouts, op parameters, constant extra inputs and weight allocation IDs.

### Cache entries

```text
<dir>/<version>/<fingerprint>.blob           compiled model: CPU and GPU blobs hold their weights, NPU blobs are weightless
<dir>/<version>/<fingerprint>.manifest       fingerprint, OpenVINO build, one line per weight, input and output port names
<dir>/<version>/<a>-<b>.weights.bin          NPU: weights file shared by the weightless blobs (<a>, <b>: fingerprints)
<dir>/<version>/<a>-<b>.weights.bin.meta     NPU: size record with a content hash, written after the weights file
```

- `<version>` is a hash of the backend's source files and the OpenVINO version. When this subdirectory has no blob yet and `<dir>` holds cached models of other versions, the backend logs a message with their size before it compiles. It does not delete them. This message and the one for a missing cached model use the error level, because `llama-cli` hides warnings by default.

- CPU and GPU: each blob holds its weights, so it can approach the model size for each compiled graph. Import still reads the blob and initializes the device.
- NPU: weightless blobs plus one shared weights file for graphs with a KV cache and for Whisper encoders with 20 or more attention layers, which compile with NPUW. The other Whisper graphs (conv, cross-attention, smaller encoders) compile without NPUW, and each blob holds its weights.
- NPU: embedding models and vision encoders are not cached (`has_index_input()`). They have a graph for each token count, so the cache would grow without a limit.
- NPU: a weightless blob that fails to import is removed with its manifest, and the next run builds it again. An import that runs out of host or device memory keeps the entry, and the error names the blob.
- Compatible prefill and decode graphs share one blob and manifest. A graph with different ports or incompatible shapes gets an exact entry instead (`compiled_graph_key()` with the disk-cache form).
- The backend writes the blob and the manifest to temporary files, then renames the blob first and the manifest last. So an interrupted export is not a cache hit.
- Changing only the dynamic token or KV sizes does not require a new entry.
- Exception: a model with one KV head whose first graph has one token. That graph gets its own entry, and a longer prompt converts it again.
- Per-key gates in Gated Delta Net (GDN) have partial support. Kimi Linear uses these gates, and dynamic batching is not fully enabled. When the OpenVINO device lacks native per-key gate support, the reference `Loop` supports one state snapshot in the GGML layout and fixes `B` (the active sequence count) during graph conversion. A different `B` needs a separate compiled graph and triggers recompilation on a cache miss.
- MTP draft graphs: a change of the active slot subset reuses the same compiled draft model. See [Compiled models and the cache](QWEN-MTP.md#compiled-models-and-the-cache).

### Cache key

- `ggml_openvino_model_fingerprint()` (`model-cache.cpp`) hashes the backend's source files, the graph signature, the raw values of `cache_settings[]`, a few more variables, the topology and output flags, the weights (source identity), the device, the model parameters, `extra_cfg` and the OpenVINO version.
- `cache_settings[]` (`model-cache.cpp`) lists the variables whose raw value is part of the key, including set versus unset.
- `ggml_openvino_model_cache_extra_cfg()` (`utils.cpp`) adds effective values, for example of `GGML_OPENVINO_ENABLE_KV_4D` and of `GGML_OPENVINO_ROPE_SINCOS` (its default depends on the device). On the NPU it also adds the weight layout of `GGML_OPENVINO_NPU_REQUANT_POLICY` and whether `Q8_0` weights stay 8-bit.
- The fingerprint also holds whether `GGML_OPENVINO_PROFILING` is `2` or more, the value of `GGML_OPENVINO_DEBUG_NODE` and, on GPU, `GGML_OPENVINO_MOE_OP=0` and `GGML_OPENVINO_ENABLE_MXFP4_GATHER_MATMUL=1`.
- It also holds the effective GDN decompose chunk (`0` when the decomposition is off).
- For NPU graphs with `GATED_DELTA_NET`, it also holds the GDN q pre-scale factor (`GGML_OPENVINO_GDN_Q_SCALE`, `0` when off). It also holds whether the backend selects the `PLUGIN` compiler for the graph, which it does when neither `GGML_OPENVINO_NPU_COMPILER_TYPE` nor `NPU_COMPILER_TYPE` in `GGML_OPENVINO_NPU_CONFIG` sets the compiler type.
- For NPU graphs with a MoE block, it also holds the effective token chunk (`GGML_OPENVINO_NPU_MOE_TOKEN_CHUNK`) and whether the prefill compiles with `NPUW_FUNCALL_ASYNC=NO`.
- For NPU static graphs, it also holds the output count, the slot count of the recurrent cache and the KV cache types.
- NPU static graphs also mix `static_cache_base_extra()` (`utils.cpp`) into the key: `GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT`, the `GGML_OPENVINO_KV_SLICE` window base, head-major KV (`GGML_OPENVINO_NPU_KV_ON_DEMAND`), KV-only prefill, the weightless weights bank, `GGML_OPENVINO_NPU_CONFIG`, the other NPU property variables, `GGML_OPENVINO_NPU_ENCODER_CONFIG` (for cacheless graphs only), and `GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED` when set. Decode graphs also hold whether `NPUW_UNFOLD_IREQS` is set (`GGML_OPENVINO_NPU_DECODE_UNFOLD`).
- Rule: a setting that changes the converted or compiled graph goes into `cache_settings[]` (raw value) or `extra_cfg` (effective value). Otherwise a run with another value imports a wrong blob.
- CMake computes the hash of the source files (`CMakeLists.txt`), and the build runs CMake again when one of them changes. A change in any `.cpp`, `.h` or `.hpp` file of the backend, also in a comment, gives new keys. So the backend does not use a blob that an older version of these files converted, and there is no cache version to increase. The hash does not cover code outside the backend directory, for example ggml or the graph code of llama.cpp.
- The key holds the operator parameters that do not change with the batch, for example a scale (LoRA adapter), a norm epsilon or the RoPE settings. `ggml_openvino_n_constant_op_params()` (`model-cache.cpp`) lists the exceptions, for example the offset of a `VIEW`. A new operator whose parameters change with the batch needs an entry there, or each batch compiles the model again.

### Cache-only mode

`GGML_OPENVINO_COMPILED_MODEL_CACHE_ONLY=1` (CPU and GPU):

- Allocates backend address space without filling weight pages.
- Weight uploads only record the source identity. They do not read or requantize the weights.
- Skips graph conversion and compilation. Runtime buffers are still allocated and populated normally.
- Fails with an error for a missing or incompatible graph, instead of compiling with absent weights.

### Source file identity

- Cache entries are identified by file identity, size, modification and change timestamps, tensor offsets, graph structure, settings, backend sources and OpenVINO version. The backend does not read the weight bytes to identify them.
- Linux uses device and inode; Windows uses volume serial and file index.
- A weight outside a file mapping (for example with non-mmap loading) has no file identity. A hash of its first and last 4 KiB identifies it.
- The backend identifies a weight when it is uploaded, also when its buffer is marked as weights only after the upload (whisper.cpp). A weight that was uploaded in parts before that is identified at its first use.
- In cache-only mode, only small weights (up to 64 MiB) may be outside a file mapping, for example the Bonsai 2 Hadamard matrix that the loader builds in memory. A larger one stops the backend with a hint to use `--load-mode mmap`.

### Import limits

- The manifest records the OpenVINO build.
- The CPU plugin cannot import MoE graphs with `GatherMatmul` ops. The backend writes no blob for them (`ggml_openvino_cpu_blob_importable()`). On the CPU, `MXFP4` MoE graphs do not use `GatherMatmul` (the MXFP4 GatherMatmul path is GPU only).

## KV cache binding

Five variables control how the backend binds the attention KV cache. Their values and defaults are in [Switches for default optimizations](OpenVINO-ENV-VARS.md#switches-for-default-optimizations) and [Experimental options](OpenVINO-ENV-VARS.md#experimental-options). Known problems: [Known Limitations](../../../../docs/backend/OPENVINO.md#known-limitations).

| Variable | Path | What it controls |
|---|---|---|
| `GGML_OPENVINO_ENABLE_KV_4D` | dynamic stateless GPU | 4-D binding for native in-place attention KV updates |
| `GGML_OPENVINO_KV_SLICE` | dynamic CPU and GPU | Binding of the attended prefix instead of the full allocation |
| `GGML_OPENVINO_KV_SLICE` | static NPU | Base of the compiled KV windows |
| `GGML_OPENVINO_GPU_KV_ROUND_UP` | dynamic stateless GPU | Rounding of the attended width |
| `GGML_OPENVINO_NPU_BLOB_PREBUILD` | static NPU | One decode graph for each KV window |
| `GGML_OPENVINO_NPU_KV_ON_DEMAND` | static NPU | KV storage that grows with the rows in use |

### 4-D KV binding on the GPU

- `GGML_OPENVINO_ENABLE_KV_4D` binds the KV cache as `[1, ctx, n_heads_kv, head_size]`, so the GPU plugin can update and read it in place.
- It uses the upstream stateless in-place attention KV update pattern where eligible. It binds full-capacity cache tensors and lets the GPU fusion expose the live prefix to attention.
- It is on by default. `GGML_OPENVINO_ENABLE_KV_4D=0` turns it off. The GPU plugin updates the 4-D cache in place ([openvino#37569](https://github.com/openvinotoolkit/openvino/pull/37569)).
- The current eligibility covers one physical stream, including unified KV. It also needs a dynamic, stateless graph that is not split (`GgmlOvDecoder::is_kvcache_4d()`).
- `-fa off` (transposed V cache) and soft-capped attention (Gemma 2) keep the full-cache layout.
- An f32 or bf16 cache keeps the sliced layout: the GPU plugin updates only an f16 or 8-bit cache in place. Attention reads a bf16 cache as f16, so values above 65504 become inf.
- A KV cache read by several layers (Gemma 4 KV sharing) keeps the full-cache layout. The GPU plugin does not read it in place in the 4-D layout, and runs the attention of those layers on its reference SDPA, which is much slower.
- Explicit split multi-slot KV keeps the full-cache path and can be much slower, even with only one active slot. Unified KV (`--kv-unified`) enables the in-place attention update for multi-slot GPU serving.
- It does not change recurrent cache handling.

### Prefix binding on CPU and GPU

- Eligible root for `GGML_OPENVINO_KV_SLICE`: a contiguous ordinary attention K/V root with one allocated stream, one active sequence at offset zero, and no sliding-window attention. For it, the backend binds a view of the allocation sized to the attended prefix, and sizes the KQ masks to match.
- Recurrent convolution/GDN caches and their rollback snapshots always keep their full bank. Sliding-window attention and other layouts use the full binding.
- The 4-D in-place attention path takes precedence. It binds the full allocation first and exposes the attended prefix inside the graph.
- Dynamic compiled blobs accept either binding, so `GGML_OPENVINO_KV_SLICE` is not part of the cache key.

### KV windows on the NPU

- `GGML_OPENVINO_KV_SLICE` sets the base of the compiled KV windows (`ggml_openvino_kv_slice_base()`). `1`, the default, selects a base of 1024 rows. Another positive value is the base in rows. `0` turns the windows off.
- The window is the smallest `base * 2^k` that covers the attended length, capped by the context (`ggml_openvino_static_kv_window()`).
- The prefill graph is compiled at the window that covers the attended length. A loaded prefill graph of a larger window also serves a shorter prompt; the extra KV rows are masked. With head-major KV (see the last item), only the exact window serves it.
- `GGML_OPENVINO_NPU_BLOB_PREBUILD=1`: decode attends the smallest window that covers the next position, with one decode graph for each window. The prefill windows are aligned to them. Every decode window is built, or read from the cache, on the first call.
- With `GGML_OPENVINO_NPU_BLOB_PREBUILD=1` and `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`, the first prompt also writes (or reads) the prefill graph of every window. Only the prefill graph in use stays loaded, unless `GGML_OPENVINO_SELF_CONTAINED_MMAP=1` or `GGML_OPENVINO_NPU_KV_ON_DEMAND=1` keeps them all loaded.
- `GGML_OPENVINO_NPU_BLOB_PREBUILD=0`, or `GGML_OPENVINO_KV_SLICE=0`: one decode graph attends the whole context, and prefill graphs are built on first use.
- `GGML_OPENVINO_NPU_KV_ON_DEMAND=1` with `GGML_OPENVINO_NPU_BLOB_PREBUILD` and `GGML_OPENVINO_KV_SLICE` on (the defaults): K is stored head-major (`[heads][rows][head_size]`) and V transposed (`[heads][head_size][rows]`), as OpenVINO GenAI does. Every static graph binds the whole storage, and attention uses V transposed. Sliding-window layers keep the ggml row layout (`ggml_openvino_npu_kv_head_major_enabled()`).

### Attended width on the GPU

- `GGML_OPENVINO_GPU_KV_ROUND_UP` controls the attended width on dynamic stateless GPU, separately from prefix binding (`ggml_openvino_gpu_kv_window()`).
- `0`: the decoder uses the GGML mask width. Ordinary GGML attention KV already pads it in steps of 256 rows.
- `1`: power-of-two windows when the graph input has more than 16 tokens, and coarser aligned steps for smaller batches. The step starts at 256 rows and doubles whenever the width reaches eight times the current step.
- Example: at 33,024 GGML rows, the added rounding can expand attention to 40,960 rows for decode or 65,536 for a larger prefill input, subject to the context cap.
- Added mask columns contain negative infinity.

### Whisper KV cache

- whisper.cpp keeps the K of all layers in one flat 1-D buffer, and the V in another one. A layer writes its new rows with a `CPY` and reads its rows as the K or V of a `FLASH_ATTN_EXT` or unfused `-nfa` `MUL_MAT` attention (which the backend fuses into `ScaledDotProductAttention`).
- On the stateless dynamic and static paths, `GgmlOvDecoder::detect_flat_kv_patterns()` replaces whole-buffer 1-D scatter/slice with per-layer virtual slices:
  - Per-layer encoder scratch (`kv_pad`): eliminated from model inputs and outputs completely.
  - Decoder self-attention (`kv_self`), dynamic GPU: binds the whole slice of each layer (`[1, n_ctx, n_head, head_size]`) as input and output, and one shared `kv_write_indices` input. `StatelessKVFusion` then updates it in place.
  - Decoder self-attention, dynamic CPU: binds the rows in use as input and only the new rows as output (`_new`). The CPU plugin would copy the whole slice, which holds the rows of all beams.
  - Decoder self-attention, static NPU: outputs the new rows (`_new`), and the host writes them back. It uses an append mask, KV windows with a base of 256, and prefill sizes of 8, 16, 64 or 256 tokens.
  - Decoder cross-attention (`kv_cross`): precomputation writes each layer's slice directly (storing `-nfa` transposed-V in token-major layout when OpenVINO owns the buffer). For read-only decoder reads over host-readable OpenVINO buffers (CPU, NPU, and GPU USM host), the backend keeps a pre-transposed copy in attention layout (`[1, n_head, rows, head_size]`, `ggml_openvino_kv_heads_tensor()`) refreshed only after a buffer write.
- The encoder and the cross-attention graph are compiled for one audio context length (`audio_ctx`). Each backend context keeps their models for the last four lengths (`max_graphs_reading_other` in `utils.h`), and `is_bound_to()` checks flat-KV view geometry so same-arena `audio_ctx` switches rebind cleanly.
- On the dynamic GPU path, unnamed flat KV buffers are allocated in USM host memory so the plugin binds their slices without a copy. Stateful graphs do not use per-layer flat-KV slices and run the attention on another backend. With `GGML_OPENVINO_ENABLE_FALLBACK=1`, `-nfa` is not supported.

## Split graphs (CPU layers)

`-ngl`, `--n-cpu-moe`, `--cpu-moe`, `-ot` and `--fit` can leave weights in a CPU buffer. The scheduler then cuts the model graph into parts for OpenVINO and for the CPU backend. Commands: [Part of a model on the CPU](COOKBOOK.md#part-of-a-model-on-the-cpu).

- `uses_host_persistent_data()` (`ggml-openvino.cpp`): on the dynamic path, `supports_op` rejects an op that reads a weight outside an OpenVINO buffer. The CPU backend runs this op. Exceptions: the lookup of an embedding table (`GET_ROWS`), `rope_freqs` and `token_types.weight`.
- An op that reads a KV cache in host memory stays on OpenVINO when its layer has a weight in an OpenVINO buffer. So the attention still runs on the device with `-nkvo`.
- The static path (NPU) does not use this check. It needs the whole graph, so it also runs the ops that read weights in host memory.
- `is_host_get_rows_graph()` (`utils.cpp`): when the first layers run on the CPU, the first OpenVINO part can hold only the lookup of the token embeddings (`GET_ROWS`). The backend reads these rows on the host and compiles no model for this part.
- Each OpenVINO part has its own compiled model. `graph_key` leaves the token count out of the input shapes (`split_input_<name>`), so prompts of different lengths share a model. The token count comes from the ROPE positions. A part without a ROPE op (only recurrent layers, or a model without ROPE such as Nemotron 3) keeps it in the shapes, so each token count has its own compiled model.
- One-token graphs: the dims of size 1 do not show which one is the token dim. `use_prompt_key_locked()` (`utils.h`) gives such a graph the key of the prompt graph. Prompt and decode then share one compiled model, and the device holds the weights once.
- `GgmlOvDecoder::has_fixed_split_input()`: an input whose token dim is not known keeps a fixed shape. The model then runs only one token count (`decoder_runtime_ctx::fixed_tokens`), and another count compiles it again.
- Weight release: the backend keeps the host weights until all parts are compiled (`ggml_openvino_evict_defer_scope`, `hits_since_compile`).
- `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1` logs the rejected ops with the reason `host weights or KV cache`.

## Static (NPU) path

These topics apply to the static path: the NPU, or any device with `GGML_OPENVINO_FORCE_STATIC=1`. The KV windows of the static path are in [KV windows on the NPU](#kv-windows-on-the-npu).

### Cacheless graphs on the NPU

Models without a KV cache (BERT-style embedding and reranking models, embeddinggemma) build attention without one (`is_cacheless_attn` in the model parameters). Qwen3-Embedding and Qwen3-Reranker have a KV cache and take the normal static path. On the NPU the cacheless graphs run on the static path:

- Each graph is a prefill of its whole input. The chunk size is the token count, so an input with another token count than the last one compiles again, and the compiled model cache does not store these models. The backend keeps one model, not one for each length: each model holds a copy of the weights. With 20 or more attention layers (`FLASH_ATTN_EXT`, or `SOFT_MAX` fed by `MUL_MAT`), they compile with NPUW unless `GGML_OPENVINO_NPU_ENCODER_CONFIG` sets `NPU_USE_NPUW=NO`.
- An encoder with learned position embeddings (BERT-style) has no RoPE position input. `find_inp_pos_tensor()` (`utils.cpp`) returns `nullptr`, and the token count comes from the compute parameters (`input_len`).
- K and V are padded on the token axis up to the mask width (`TAG_NO_CACHE_PAD`, `translate_pad()`). A static graph keeps the padding of the op parameters, because the NPU compiler needs an upper bound for every dimension. The dynamic path takes the padding from the mask at run time.
- The softmax mask keeps the mask width, and the mask has no KV window (`GgmlOvDecoder::get_graph_input_shape()`).

### KV-only prefill

On the static path (NPU, or any device with `GGML_OPENVINO_FORCE_STATIC=1`), models whose tail layers read the KV cache of an earlier layer (Gemma 3n/4 E-series) get a KV-only prefill by default.

- The static prefill graph is compiled with only the KV-cache writes as outputs (`openvino/pass/keep_cache_results.cpp`).
- Everything that only feeds the logits is dropped from that graph: every KV-shared layer, plus the LM head.
- When the batch needs logits, the decode graph runs once on the output token. It rewrites the KV rows of that token and computes the dropped layers against the complete cache.
- With decode KV windows (`GGML_OPENVINO_NPU_BLOB_PREBUILD=1`), the output step runs the decode graph of the window that covers the output token.
- It is used only when attention ops of the graph share a KV cache tensor and the graph has no recurrent state.
- The first call of a graph decides. A first call with more than one output token uses the full prefill for that graph.
- If a later batch needs more than one output token, or the output step fails, the backend logs a warning and uses the full prefill from then on.
- `GGML_OPENVINO_KV_ONLY_PREFILL=0` turns it off.

### NPU host gather

`GGML_OPENVINO_NPU_HOST_GATHER` (NPU only, on by default; `0` turns it off) gathers the rows of large host-resident embedding tables on the host.

- Applies to tables of at least 64 MiB in host memory with raw GGUF rows: a CPU buffer, or an OpenVINO buffer with `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` set.
- The static graph gets the gathered rows through a `ggml_host_rows_<node>` input instead of an OpenVINO `Gather` over the table.
- Without it, NPUW lifts the table to a function input. Gathering from an input that large costs about as much as streaming the whole table on every call.
- A table used only for such lookups (the Gemma 3n/4 per-layer embedding table) is not converted or bound to the NPU at all.

## Multimodal

Image and audio input is experimental. Supported models and limits: [Known Limitations](../../../../docs/backend/OPENVINO.md#known-limitations). Commands: [Image input](COOKBOOK.md#image-input).

- Qwen3.5 reuses its vision graph across image resolutions. `GgmlOvDecoder::is_dynamic_vision_graph()` accepts the graph: image patches (`IM2COL`), vision RoPE and attention, with only inputs and weights at the graph boundary.
- Qwen3-VL on the NPU uses the `inp_raw` dimensions in `graph_key` to distinguish patch grids. The encoder has no KV cache and takes all four position planes unchanged. For language model prefill, read each plane at a stride of `inp_pos->ne[0] / 4` and pad it separately.
- Qwen3-VL 4B emits one row of 10240 floats per image token: the main embedding and three DeepStack features of 2560 floats each. Chunk and pad the full `inp_embd` rows before the `VIEW` operations select the features.
- With M-RoPE, a 22 x 18 image grid advances the text position by 22 but occupies 396 KV rows. The NPU window must cover the physical K write indices, including on the text steps after the image. The first position plane alone does not give the KV length.
- Gemma 4 uses resolution-specific encoder graphs. `graph_key` holds the image input shape. On the static path, `GET_ROWS` can read either full plane of the dense 3-D position table, so X and Y use separate indices without a CPU split.
- In the Gemma 4 language model, an image batch supplies one padding ID to `inp_per_layer_multimodal`. Keep that ID (or its single host-gathered row) fixed across prefill chunks and broadcast its embedding over the image tokens. Ordinary text IDs still advance with the chunk.
- The small preprocessing graph has no weights. It takes the naive path, which compiles it on every call (`naive_compute()` in `utils.cpp`).
- Audio encoders (for example Gemma 4) read overlapping 1D windows. `is_sliding_window_view()` accepts such a view, and `process_view_input_new()` translates it.

## Reading graph dumps

`GGML_OPENVINO_DUMP_CGRAPH=1` writes the GGML graph to `cgraph_ov.txt` ([Debug output](OpenVINO-ENV-VARS.md#debug-output)). The file holds only the last graph, before `get_compute_graph()`, so it also lists the branches that the backend drops. Commands: [Profiling and debug dumps](COOKBOOK.md#profiling-and-debug-dumps).

- Each node line shows the shape, op, name, strides, buffer, the `compute` and `output` flags, and `view_offs`.
- Dump shapes use GGML order `[width, rows, dim2, dim3]`. OpenVINO reverses it.
- `view_offs` is in bytes. For example, one Qwen3.6 logits row of 248320 F32 values occupies `248320 * 4 = 993280` bytes.
- Buffer labels describe GGML storage, not the device that executes imported GPU operations.
- Enable dumps only for diagnosis.

## Glossary

- **Bank**: a ggml recurrent cache tensor with one row per slot, for example `cache_r` or `cache_s`. See [QWEN-MTP.md](QWEN-MTP.md#buffer-ownership-and-operation-boundaries).
- **Blob**: a compiled model that `export_model()` wrote to a file.
- **Cache entry**: a blob with its manifest, and on the NPU the shared weights file.
- **Compiled model**: an `ov::CompiledModel` in memory, from `compile_model()` or `import_model()`.
- **Dynamic path**: CPU and GPU execution. The token and KV dimensions are dynamic, so one compiled model serves different batch and context sizes.
- **GDN**: Gated Delta Net, the recurrent linear attention of Qwen3.5 and Qwen3.6 (`GGML_OP_GATED_DELTA_NET`).
- **KV window**: a KV length of `base * 2^k` rows that a static graph is compiled for.
- **MTP**: multi-token prediction. A Qwen3.5/3.6 model with MTP weights drafts tokens with its MTP layer (`--spec-type draft-mtp`).
- **Naive path**: op-by-op translation of small graphs and graphs without weights, compiled on every call.
- **NPUW**: the NPU wrapper in the OpenVINO NPU plugin. It partitions models and shares weights between compiled models through a weights bank.
- **Replay**: after MTP rejects a draft suffix, the next batch first replays the kept pending tokens through the recurrent layers.
- **SDPA**: the OpenVINO `ScaledDotProductAttention` op, which reads the attention K/V.
- **Sequence**: a llama.cpp sequence (`seq_id`). One slot runs one sequence.
- **Slot**: one of the parallel sequences that llama-server (`-np`) serves. An active slot has tokens in the current batch.
- **Static path**: NPU execution, or any device with `GGML_OPENVINO_FORCE_STATIC=1`. Shapes are fixed: a prefill model with a fixed chunk and decode models, or one model per token count for a cacheless graph.
- **Stateless**: the default execution. The KV cache and the recurrent state stay in ggml buffers, which the backend binds as model inputs and outputs. Stateful execution (deprecated) keeps the KV cache inside the OpenVINO model.
- **UD**: Unsloth Dynamic, the quantization recipe of the Unsloth GGUF files.
- **USM**: Unified Shared Memory, the Intel OpenCL extension for device, host and shared allocations. On the GPU, the backend allocates the KV and recurrent cache buffers as USM device memory.

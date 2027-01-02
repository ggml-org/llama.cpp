# OpenVINO backend environment variables for development

This file lists the developer `GGML_OPENVINO_*` variables. They are for debugging, comparisons and experiments, and they can change or be removed.

- User variables and the rules for values: [docs/backend/OPENVINO.md](../../../../docs/backend/OPENVINO.md#configuration).
- Commands that use these variables: [COOKBOOK.md](COOKBOOK.md).
- Default column: the value that applies when the variable is not set. unset: no value applies; the description or the notes say what happens.

Contents:

- [Debug output](#debug-output)
  - [Dumps](#dumps)
  - [Logs](#logs)
  - [In-process graph cache](#in-process-graph-cache)
  - [NPUW dumps](#npuw-dumps)
- [Switches for default optimizations](#switches-for-default-optimizations)
  - [KV cache binding](#kv-cache-binding)
  - [Graph and ops](#graph-and-ops)
  - [NPU](#npu)
- [Memory optimization](#memory-optimization)
- [Experimental options](#experimental-options)
- [Deprecated: stateful execution](#deprecated-stateful-execution)
- [Plugin properties set by the backend](#plugin-properties-set-by-the-backend)
  - [All devices](#all-devices)
  - [NPU plugin properties](#npu-plugin-properties)
  - [GPU and CPU plugin properties](#gpu-and-cpu-plugin-properties)
- [Older variable names](#older-variable-names)

## Debug output

These variables write dumps and logs. Examples: [Profiling and debug dumps](COOKBOOK.md#profiling-and-debug-dumps).

### Dumps

These variables write the graphs, the OpenVINO IR and the tensor values.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_DEBUG_INPUT` | all | Boolean | `0` | Print the input tensors. |
| `GGML_OPENVINO_DEBUG_NODE` | all | String | unset | Add the named graph nodes as outputs of the compiled model. Separate several names with commas. |
| `GGML_OPENVINO_DEBUG_OUTPUT` | all | Boolean | `0` | Print the output tensors. |
| `GGML_OPENVINO_DUMP_CGRAPH` | all | Boolean | `0` | Write the GGML compute graph to `cgraph_ov.txt`. |
| `GGML_OPENVINO_DUMP_IR` | all | Boolean | `0` | Write the OpenVINO IR of each converted graph to the current directory. |

Notes:

- `GGML_OPENVINO_DUMP_CGRAPH` writes the graph before the backend filters it to the COMPUTE nodes. Each graph call overwrites `cgraph_ov.txt`.
- `GGML_OPENVINO_DUMP_CGRAPH` also logs replay details on the CPU and the GPU (see [Testing and profiling](QWEN-MTP.md#testing-and-profiling)). On the GPU, it logs the number of GDN groups that run as `PagedGatedDeltaNet` (`paged GDN: <n> groups`, INFO level).
- How to read `cgraph_ov.txt`: [Reading graph dumps](README.md#reading-graph-dumps).
- `GGML_OPENVINO_DUMP_IR` file names:
  - Dynamic path (CPU, GPU): `model_<timestamp>.xml`.
  - Static path (NPU, or `GGML_OPENVINO_FORCE_STATIC`): `model_prefill_<timestamp>.xml` and `model_decode_<timestamp>.xml`.
  - The KV window graphs that one call builds (`GGML_OPENVINO_NPU_BLOB_PREBUILD`) share one timestamp, so each window overwrites the file of the previous one.
  - Small graphs of op tests: `IR_naive.xml`. Each graph overwrites it.

### Logs

These variables log graph, op and tensor details.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_DEBUG_DYNAMIC_DIMS` | all | Boolean | `0` | At graph decode, print each node and its sources with their shapes. See the notes. |
| `GGML_OPENVINO_DIAG_GRAPH_IO` | all | Boolean | `0` | When a tensor binding or `infer()` throws, log the graph key and the model and bound tensor shapes. |
| `GGML_OPENVINO_LOG_SUPPORTS_OP` | all | Integer | `0` | Log what `supports_op` accepts and rejects. `1`: summary at exit. `2`: also each call. |
| `GGML_OPENVINO_LOG_SWA_LAYERS` | all | Boolean | `0` | Log the attention extent of each layer and its sliding-window use, on an `ov-swa:` line (WARN level). |
| `GGML_OPENVINO_LOG_UNSUPPORTED_OPS` | all | Boolean | `0` | Log each op that the backend does not support, with the tensor details and the reason. |
| `GGML_OPENVINO_PRINT_CGRAPH_TENSOR_ADDRESS` | all | Boolean | `0` | Print the tensor address map once. |

Notes:

- `GGML_OPENVINO_DEBUG_DYNAMIC_DIMS`: `*` marks the dynamic (token) dimension.
- `GGML_OPENVINO_LOG_UNSUPPORTED_OPS`: the reason `host weights or KV cache` marks an op of a layer that llama.cpp keeps on the CPU. It is not an error. See [Split graphs](README.md#split-graphs-cpu-layers).
- `GGML_OPENVINO_LOG_SUPPORTS_OP=2`: the lines of the first calls are missing. These calls come before the log handler prints anything. The summary at exit counts them.
- `GGML_OPENVINO_LOG_SUPPORTS_OP` counts calls, including rejections of scaled matmuls (`ggml_mul_mat_ext`, `ggml_mul_mat_id_ext`), not graph splits. Set `GGML_OPENVINO_LOG_UNSUPPORTED_OPS=1` to log the rejection reasons.

### In-process graph cache

These variables control the in-process cache of compiled models and decoders.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_DISABLE_CACHE` | all | Boolean | `0` | Turn the in-process cache of compiled models and decoders off. |
| `GGML_OPENVINO_FULL_GRAPH_KEY` | all | Boolean | `0` | Add the external inputs of a graph to the cache key. See the notes. |

Notes:

- `GGML_OPENVINO_FULL_GRAPH_KEY`: use it when two different graphs could share the default key. What the default key holds: [In-process caches](README.md#in-process-caches).

### NPUW dumps

These variables pass the NPUW dump options to the NPU plugin. They need an OpenVINO developer build (`NPU_PLUGIN_DEVELOPER_BUILD`).

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_NPUW_DUMP_IO` | NPU | String | unset | Passed to OpenVINO unchanged as `NPUW_DUMP_IO`. |
| `GGML_OPENVINO_NPUW_DUMP_SUBS` | NPU | String | unset | Dump NPUW subgraphs: `YES` (all), `MIN` (unique function bodies), `last`, or indices such as `0,2`. |
| `GGML_OPENVINO_NPUW_DUMP_SUBS_DIR` | NPU | String | unset | Directory for the NPUW subgraph dumps. |
| `GGML_OPENVINO_NPUW_DUMP_SUBS_ON_FAIL` | NPU | String | unset | Passed to OpenVINO unchanged as `NPUW_DUMP_SUBS_ON_FAIL`. |

## Switches for default optimizations

Each variable turns off an optimization that is on by default, or sets its strength. Use them to find the cause of a wrong result or of a speed change.

### KV cache binding

These variables control how the backend binds the attention KV cache. Details: [KV cache binding](README.md#kv-cache-binding).

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_KV_SLICE` | all | Integer | `1` | Bind the KV cache, and size the KQ masks, at the attended length instead of the full context. `0`: off. |
| `GGML_OPENVINO_ENABLE_KV_4D` | GPU | Boolean | `1` | Bind the KV cache as `[1, ctx, n_heads_kv, head_size]` for in-place updates. See the notes. |
| `GGML_OPENVINO_GPU_KV_ROUND_UP` | GPU | Boolean | `1` | Round the attended width up on dynamic stateless GPU. `0` uses the GGML mask width. |
| `GGML_OPENVINO_NPU_BLOB_PREBUILD` | NPU | Boolean | `1` | One decode graph for each KV window. `0`: one decode graph for the whole context. See the notes. |

Notes:

- `GGML_OPENVINO_KV_SLICE`: `1` is on with KV window base 1024. `N` (a multiple of 256) is on with KV window base `N`. The base applies to the static NPU path; dynamic CPU and GPU graphs use the value only as on or off.
- `GGML_OPENVINO_KV_SLICE=0`: `llama-bench -d` fails on the NPU.
- `GGML_OPENVINO_ENABLE_KV_4D`: `0` turns it off. The cases that do not use it are in [4-D KV binding on the GPU](README.md#4-d-kv-binding-on-the-gpu).
- `GGML_OPENVINO_NPU_BLOB_PREBUILD`: the backend builds the window graphs, or reads them from the compiled model cache, at the first call. The KV window base comes from `GGML_OPENVINO_KV_SLICE`.

### Graph and ops

These variables turn off graph transformations and output bindings.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_DISABLE_SHAPE_FROM_MASK` | CPU, GPU | Boolean | `0` | `1` passes the sequence count and the attended KV length as separate inputs. |
| `GGML_OPENVINO_DISABLE_ELTWISE_RANK_ALIGN` | GPU | Boolean | `0` | By default the operands of an element-wise op get the same rank. `1` turns this off. |
| `GGML_OPENVINO_DISABLE_PAGED_GDN` | GPU | Boolean | `0` | `1` keeps a plain `GATED_DELTA_NET` on the `GatedDeltaNet` op instead of `PagedGatedDeltaNet`. See the notes. |
| `GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS` | GPU | Boolean | `0` | `1` stops the direct binding of output tensors in GPU buffers to the infer request. |
| `GGML_OPENVINO_MOE_OP` | GPU | Boolean | `1` | `0` keeps the unfused GatherMatmul path for mixture-of-experts layers. |

Notes:

- `GGML_OPENVINO_DISABLE_SHAPE_FROM_MASK`: by default the model reads the two values from the KQ mask shape, so the GPU plugin can select its fused attention kernel.
- `GGML_OPENVINO_DISABLE_ELTWISE_RANK_ALIGN`: the rank alignment runs on every GPU graph. It works around a GPU plugin defect: an element-wise op with operands of different rank gives wrong results when the plugin fuses it into RMS norm.
- `GGML_OPENVINO_DISABLE_PAGED_GDN`: by default a plain `GATED_DELTA_NET` (no replay) runs as `PagedGatedDeltaNet`, which updates the recurrent cache in place. `1` keeps the cache rows as model outputs. See [Plain GDN on PagedGatedDeltaNet](QWEN-MTP.md#plain-gdn-on-pagedgateddeltanet).
- `GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS`: the direct binding applies to dynamic graphs that are not split. When the shape and the type of the output match, the backend reuses the tensor of the last call. Otherwise it binds the GPU buffer through a new remote tensor.

### NPU

These variables turn off or tune NPU-specific optimizations.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_GDN_Q_SCALE` | NPU | Float | `64` | Factor of the GDN q pre-scaling. `0` or a negative value turns it off. See the notes. |
| `GGML_OPENVINO_NPU_FAST_MASK` | NPU | Boolean | `1` | Write the prefill attention mask into the input tensor, with no intermediate copy. See the notes. |
| `GGML_OPENVINO_NPU_L0_HOST_TENSORS` | NPU | Boolean | `1` | Keep the buffers that the backend allocates (weights, KV cache, compute) in Level Zero host memory. See the notes. |
| `GGML_OPENVINO_NPU_MOE_TOKEN_CHUNK` | NPU | Integer | `0`, or `64` with a cache | MoE models: tokens per expert call in prefill (`NPUW_MOE_TOKEN_CHUNK_SIZE`). A positive value compiles that one size. `0` or less means the default. See the notes. |

Notes:

- `GGML_OPENVINO_GDN_Q_SCALE`: the pre-scaling keeps the GDN output above the FP16 flush-to-zero floor of the NPU. Positive values below `64` are raised to `64`.
- `GGML_OPENVINO_NPU_FAST_MASK` does not change the result.
- `GGML_OPENVINO_NPU_L0_HOST_TENSORS`: the plugin reads Level Zero host memory without an extra copy. If the Level Zero allocation fails, the backend uses plain RAM, or the `GGML_OPENVINO_COMPILE_MEM_SPILL` files when the spill is on. With `GGML_OPENVINO_RELEASE_WEIGHTS=1`, the weight buffers do not use Level Zero host memory.
- `GGML_OPENVINO_NPU_MOE_TOKEN_CHUNK`: with a positive value, an expert with more tokens than the chunk runs in several calls, and an expert with fewer tokens runs one padded call. With the default `0`, NPUW compiles 8 sizes (16 to 512) and picks for each call the smallest size that covers the tokens the expert has left, so there is less padding. It compiles 8 models instead of 1, so the first prefill compile can take longer. With `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` or `GGML_OPENVINO_CACHE_DIR`, the default is `64`, also when you set `0`: with the `DRIVER` compiler, inference fails when the 8 sizes come from a cache. The value is part of the compiled model cache key. `NPUW_MOE_TOKEN_CHUNK_SIZE` in `GGML_OPENVINO_NPU_CONFIG` takes precedence.

## Memory optimization

These variables lower the RAM peak. They do not change the output, except `GGML_OPENVINO_GPU_HOST_GET_ROWS` (see the notes). Commands: [Lower memory use](COOKBOOK.md#lower-memory-use).

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_COMPILE_MEM_SPILL` | all | Float | `0`; `0.1` with `GGML_OPENVINO_MEMORY_OPTIMIZE=1` (CPU, GPU) | Back the buffers in RAM (weights, KV cache, compute) with files. See the notes. |
| `GGML_OPENVINO_COMPILE_MEM_SPILL_DIR` | all | String | `/var/tmp`, Windows: the temp directory | Directory for the `GGML_OPENVINO_COMPILE_MEM_SPILL` files. Use real storage, not tmpfs. |
| `GGML_OPENVINO_MEMORY_OPTIMIZE` | all | Boolean | unset | Set the defaults of the other memory variables (see the notes). An explicit value wins. |
| `GGML_OPENVINO_REDUCE_COMPILE_MEM` | all | Boolean | `0`; `1` with `GGML_OPENVINO_MEMORY_OPTIMIZE=1` | Create fewer weight nodes during compilation. See the notes. |
| `GGML_OPENVINO_GPU_HOST_GET_ROWS` | GPU | Boolean | `0`; `1` with `GGML_OPENVINO_MEMORY_OPTIMIZE=1` | `1` leaves the lookup of a weight table in host memory, such as the token embeddings, to the CPU backend. See the notes. |
| `GGML_OPENVINO_RELEASE_WEIGHTS` | GPU, NPU | Boolean | `1` on GPU; on NPU `0`, `1` with `GGML_OPENVINO_MEMORY_OPTIMIZE=1` | Release the weight buffers in RAM once the device has its own copy. `0` keeps them. See the notes. |
| `GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB` | NPU | Integer | `2048` | With `GGML_OPENVINO_SELF_CONTAINED_MMAP=1`, or on Windows with the spill on, buffers of this size or larger do not use Level Zero host memory. See the notes. |

Notes:

- `GGML_OPENVINO_MEMORY_OPTIMIZE=1` sets `GGML_OPENVINO_REDUCE_COMPILE_MEM=1`, `GGML_OPENVINO_COMPILE_MEM_SPILL=0.1` (CPU and GPU), `GGML_OPENVINO_RELEASE_WEIGHTS=1` (GPU and NPU) and `GGML_OPENVINO_GPU_HOST_GET_ROWS=1` (GPU).
- `GGML_OPENVINO_MEMORY_OPTIMIZE=0` also sets `GGML_OPENVINO_RELEASE_WEIGHTS=0`, so on the GPU the weights stay in RAM.
- `GGML_OPENVINO_REDUCE_COMPILE_MEM` and `GGML_OPENVINO_GPU_HOST_GET_ROWS` unset: the value of `GGML_OPENVINO_MEMORY_OPTIMIZE`, else `0`.
- `GGML_OPENVINO_COMPILE_MEM_SPILL` backs the buffers with files, so the kernel can drop their pages. Values:
  - `0`: off.
  - `1`: on, but the kernel drops the pages only when RAM runs out. The RAM peak does not change while RAM is free.
  - A fraction between `0` and `1`: on. While the model loads and compiles, at most this fraction of the spilled weights stays in RAM, also when RAM is free. `0.1` keeps 10%. Needs Linux 5.4 or later; on Windows a fraction spills without a limit, as `1`.
  - Unset: `0.1` with `GGML_OPENVINO_MEMORY_OPTIMIZE=1` on CPU and GPU, else `0`.
- A fraction lowers the peak the most. The pages of the model file are dropped too. The first token can come later, while the weights are written to disk.
- Each start writes the buffers to disk: the load takes longer, and decoding can be a little slower.
- The backend reserves the disk space when it creates the files (not for rewrites on btrfs or ZFS). It needs more than the model size, and on CPU also the KV cache. With too little space, the backend warns and uses RAM.
- `GGML_OPENVINO_COMPILE_MEM_SPILL_DIR` on tmpfs (`/tmp` on many systems): the backend warns and uses RAM.
- NPU: only an explicit `GGML_OPENVINO_COMPILE_MEM_SPILL` value turns the spill on. The spill applies only to NPU buffers without Level Zero host memory:
  - With `GGML_OPENVINO_NPU_L0_HOST_TENSORS=0`: all buffers.
  - With `GGML_OPENVINO_SELF_CONTAINED_MMAP=1` or, on Windows, always: the weight buffers of at least `GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB`. Other buffers of that size, such as a large KV cache or compute buffer, use demand-zero memory. Smaller buffers keep their Level Zero host memory.
  - With `GGML_OPENVINO_NPU_KV_ON_DEMAND=1`: the KV cache buffer.
  - Buffers whose Level Zero allocation fails.
  - With `GGML_OPENVINO_RELEASE_WEIGHTS=1`: the weight buffers.
- `GGML_OPENVINO_COMPILE_MEM_SPILL` and `GGML_OPENVINO_COMPILE_MEM_SPILL_DIR` are not part of the compiled model cache key. The backend ignores both in cache-only mode.
- `GGML_OPENVINO_GPU_HOST_GET_ROWS`: llama.cpp keeps `token_embd.weight` in host memory: mapped from the model file, or read into a host buffer with `-lm none`, `-lm mlock` or `-lm dio`. By default its lookup runs in the OpenVINO graph, so the whole table is converted to INT8 and copied to the GPU. With `1` the CPU backend reads the rows from host memory, as other GPU backends do. This lowers the RAM peak, and the decode speed stays the same. The output can differ slightly, as the rows are no longer requantized to INT8. Models that share this table with the output layer still copy it to the GPU for the output.
  - The OpenVINO graph then reads the looked-up rows as an f32 input of row width x tokens, for example 18 MiB for the per-layer rows of gemma-4-E2B at 512 tokens. The backend copies host inputs of up to 4 MiB into its own USM host tensors, which the GPU plugin uses without a copy. A larger plain host input gets a device buffer in the GPU plugin, which copies the input into it on every call (`SyncInferRequest::prepare_input`). With the default limit, this copy made prefill slower, for example on gemma-3n-E2B. The backend therefore stages the looked-up rows at any size: one memcpy into a USM host tensor per call, and the prefill speed is that of the default.
- `GGML_OPENVINO_RELEASE_WEIGHTS` (Linux and Windows): the compiled model keeps its own copy of the weights. Before a new compile or a host read, the backend writes the released weights again from the model file. It is off when the model file is not memory-mapped (`-lm none`, `-lm mlock` or `-lm dio`) and in cache-only mode.
- `GGML_OPENVINO_RELEASE_WEIGHTS` drops each weight as soon as the GPU plugin has uploaded it, so the RAM peak of the first compile is lower too. This needs OpenVINO 2026.5 (2026.5.0 or 2026.5.1), on Linux or Windows, checked when the backend is built. With other versions, the weights are released after compilation. A model with a part on the CPU ([Split graphs](README.md#split-graphs-cpu-layers)) keeps them until all its parts are compiled.
- `GGML_OPENVINO_RELEASE_WEIGHTS` on the NPU: the weight buffers use plain memory instead of Level Zero host memory, and the backend releases them after each NPU compile. A prompt that reaches a new prefill KV window compiles it, and first writes the weights again from the model file, so that prompt takes longer. The backend ignores the variable when `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` is set; there, use `GGML_OPENVINO_SELF_CONTAINED_MMAP=1`.
- `GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB` applies with `GGML_OPENVINO_SELF_CONTAINED_MMAP=1`, and on Windows NPU with the spill on. Buffers of this size or larger use demand-zero memory instead of Level Zero host memory, and a weight buffer moves to the `GGML_OPENVINO_COMPILE_MEM_SPILL` files when the spill is on. This applies to any buffer of that size, also the KV cache and compute buffers: the backend does not know what a buffer holds when it allocates it. To keep a large KV cache in Level Zero host memory, set `GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB` above the KV cache size.
  - Lower it, for example to `256`, when a long context fails at inference with `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY`. The compute buffer then leaves Level Zero host memory. A KV cache or recurrent-state buffer of that size also leaves it, and the NPU plugin then copies it on each inference. Example: [Qwen3.6-35B-A3B on the NPU](COOKBOOK.md#qwen36-35b-a3b-on-the-npu).

## Experimental options

Most of these options are off by default. They are not validated for general use: some help on one model or device and give a wrong or slower result on another.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_ENABLE_FALLBACK` | all | Boolean | `0` | Detect graphs split between OpenVINO and another backend, and translate them as partial graphs. |
| `GGML_OPENVINO_KV_SCATTER_ELEMENTS` | all | Boolean | `0` | In stateless execution, write single KV rows with `ScatterElementsUpdate`, not `ScatterUpdate`. |
| `GGML_OPENVINO_NATIVE_SOFTPLUS` | all | Boolean | `0` | Translate `SOFTPLUS` to the OpenVINO `SoftPlus` op. Default: `relu(x) + log1p(exp(-abs(x)))`. |
| `GGML_OPENVINO_ENABLE_MXFP4_GATHER_MATMUL` | GPU | Boolean | `0` | Load MXFP4 MoE experts as f4e2m1 weights and f32 scales and run them as `GatherMatmulCompressed`. See the notes. |
| `GGML_OPENVINO_FORCE_STATIC` | CPU, GPU | Boolean | `0` | Run the NPU static-shape path on the CPU or the GPU. See the notes. |
| `GGML_OPENVINO_GDN_DECOMPOSE_CHUNK` | NPU | Integer | `16` | Tokens in one chunk when `GGML_OPENVINO_GDN_DECOMPOSE` is on. See the notes. |
| `GGML_OPENVINO_GDN_NATIVE_STATE` | NPU | Boolean | `0` | Keep the `GATED_DELTA_NET` state in the layout of the OpenVINO op instead of the GGML layout. |
| `GGML_OPENVINO_NPU_DECODE_UNFOLD` | NPU | Boolean | `0` | Set `NPUW_UNFOLD_IREQS=YES` on the decode graph only. Not for Gemma 4 E2B. See the notes. |
| `GGML_OPENVINO_NPU_DECODE_KV_ROWS` | NPU | Boolean | `0` | Decode graphs output only the new KV rows, and the host copies them into the KV cache. |
| `GGML_OPENVINO_NPU_DECODE_LEAN_STATE` | NPU | Boolean | `0` | Models with a recurrent state (for example Qwen3.5 and LFM2): the decode graph reads and writes the state without the slot copy and the reset. See the notes. |
| `GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED` | NPU | Boolean | `0` | MoE models: the single-token decode graph selects the routed experts on the device. Not for Lunar Lake. See the notes. |
| `GGML_OPENVINO_NPU_KV_ON_DEMAND` | NPU | Boolean | `0` | Keep the ggml KV buffer non-resident and bind per-layer storage that grows with the rows in use. |

Notes:

- `GGML_OPENVINO_ENABLE_FALLBACK`: by default, the backend treats every graph as a complete model graph. Partial graphs do not use the compiled model cache.
- `GGML_OPENVINO_ENABLE_MXFP4_GATHER_MATMUL`: needs a GPU plugin that runs `GatherMatmulCompressed` with f4e2m1 weights ([openvinotoolkit/openvino#39555](https://github.com/openvinotoolkit/openvino/pull/39555)); without it the GPU graph fails to compile. Off, MXFP4 experts are converted to i4 during loading, which is lossy. Layout: [MXFP4 expert weights](README.md#mxfp4-expert-weights).
- `GGML_OPENVINO_FORCE_STATIC`: use it to separate translation bugs from NPU plugin or driver problems.
- `GGML_OPENVINO_FORCE_STATIC` also runs the NPU translation of MoE blocks. It computes every expert on the CPU or the GPU and is slow.
- `GGML_OPENVINO_GDN_DECOMPOSE_CHUNK`: a power of 2 from 2 to 128. Other values use `16`.
- `GGML_OPENVINO_GDN_DECOMPOSE_CHUNK` applies to static GDN graphs on the NPU.
- `GGML_OPENVINO_GDN_NATIVE_STATE`: every `GATED_DELTA_NET` must then run on the OpenVINO backend. The load aborts if one would run on the CPU backend.
- With `GGML_OPENVINO_GDN_NATIVE_STATE`, saved states and `GGML_OPENVINO_DEBUG_NODE` dumps hold the OpenVINO layout. `test-backend-ops` fails with it.
- `GGML_OPENVINO_NPU_DECODE_UNFOLD`: do not use it with Gemma 4 E2B, where the output is wrong. An explicit `GGML_OPENVINO_NPUW_UNFOLD_IREQS` or `GGML_OPENVINO_NPU_CONFIG` value takes precedence.
- `GGML_OPENVINO_NPU_DECODE_UNFOLD` has no effect on graphs with a MoE block, which get `NPUW_UNFOLD_IREQS=NO`.
- `GGML_OPENVINO_NPU_DECODE_KV_ROWS`: without it, the NPU copies the whole KV cache in every decode step to write one row, so decode slows down as the context grows.
- `GGML_OPENVINO_NPU_DECODE_KV_ROWS` applies to K only with flash attention off, because V is stored transposed. It has no effect with `GGML_OPENVINO_KV_SCATTER_ELEMENTS=1` or `GGML_OPENVINO_NPU_KV_ON_DEMAND=1`.
- `GGML_OPENVINO_NPU_DECODE_LEAN_STATE`: applies to all recurrent states, for example of `GATED_DELTA_NET` layers and of the short convolutions of LFM2. With one slot (`-np 1`), the static decode graph uses the state input as it is and returns the new state as the whole cache, without the `Gather` by the slot index, the reset `Select` and the `Slice` and `Concat` of the write. The host clears the rows to reset before the inference. Prefill graphs do not change.
- `GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED`: on the Lunar Lake NPU, the generated text is unstable with it, so keep the default there. The weights of the top-k experts are gathered by the router's indices before their dequantization (the scales on the expert axis), and only those experts are computed, as with the `DEVICE_ROUTED` MoE hint of the NPUW LLM pipeline. NPUW then isolates no experts: the decode graph gets `NPUW_ONLINE_PIPELINE=REP`, `NPUW_ONLINE_KEEP_BLOCK_SIZE=4` (the smallest repeating block that is kept: 4 layers, with the expert weights as function inputs read from the weights bank) and `NPUW_UNFOLD_IREQS=YES`. Prefill stays host-routed. Without it the decode graph computes all experts per token batch and NPUW routes them on the host. If the NPU compile of the decode graph fails, the error says so and names the option. On a 32 GB machine with an 18 GB NPU shared memory limit, a 35B model with group-128 weights runs out of NPU shared memory in this mode; `GGML_OPENVINO_NPU_REQUANT_POLICY=channel-wise` needs less.
- `GGML_OPENVINO_NPU_KV_ON_DEMAND`: with it, a large `-c` costs memory only for the context that is reached. `llama-perplexity` fails with it.
- The KV layout of `GGML_OPENVINO_NPU_KV_ON_DEMAND`: [KV windows on the NPU](README.md#kv-windows-on-the-npu).

## Deprecated: stateful execution

The variable below applies only to stateful execution (`GGML_OPENVINO_STATEFUL_EXECUTION=1`), which is deprecated. See [Deprecated](../../../../docs/backend/OPENVINO.md#deprecated).

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_DISABLE_KV_STATE_RELAYOUT` | CPU, GPU | Boolean | `0` | `1` keeps the original layout of the KV state. |

Notes:

- `GGML_OPENVINO_DISABLE_KV_STATE_RELAYOUT`: by default the backend moves the sequence axis of the KV state, so new tokens are appended in place.

## Plugin properties set by the backend

The backend sets the OpenVINO plugin properties below. The format and the rules of `GGML_OPENVINO_NPU_CONFIG`, `GGML_OPENVINO_GPU_CONFIG` and `GGML_OPENVINO_CPU_CONFIG` are in [Plugin properties](../../../../docs/backend/OPENVINO.md#plugin-properties).

### All devices

The backend sets these properties on every device:

- `ENABLE_PROFILING` with `GGML_OPENVINO_PROFILING=2` or higher.
- `EXECUTION_MODE_HINT` on the small graphs of op tests: `PERFORMANCE` for a graph that starts with `MUL_MAT`, `ACCURACY` for the others.

### NPU plugin properties

The backend sets the properties below for the NPU. `GGML_OPENVINO_NPU_CONFIG` can change them and add others.

| Property | Type | Backend default | OpenVINO default | Description |
|---|---|---|---|---|
| `NPU_USE_NPUW` | Boolean | `YES` | `NO` | Use NPUW, the OpenVINO layer that splits a model into parts and compiles them for the NPU. |
| `NPUW_DEVICES` | String | `NPU` | `NPU,CPU` | Devices that NPUW tries for each part, in order. With `NPU` only, no part runs on the CPU. |
| `NPUW_FOLD` | Boolean | `YES` | `NO` | Compile the repeating blocks of the model once and reuse them. |
| `NPUW_FUNCALL_FOR_ALL` | Boolean | `YES` | `NO` | Make every part of the model a function, not only the repeating blocks. |
| `NPUW_FUNCALL_ASYNC` | Boolean | `YES`, `NO` for the prefill graph of a MoE model | `NO` | Run a function and the preparation of the next one as a pipeline. See the notes. |
| `NPUW_WEIGHTS_BANK` | String | `shared` | empty | Name of the weights bank. Graphs with the same name share one copy of the weights. |
| `NPUW_DQ` | Boolean | `YES` | `NO` | Apply the dynamic quantization transformations in the plugin. |
| `NPUW_DQ_FULL` | Boolean | `NO` | `YES` | Apply the full dynamic quantization pipeline in the plugin. |
| `NPU_COMPILER_DYNAMIC_QUANTIZATION` | Boolean | `YES` | `NO` | Dynamic quantization in the NPU compiler. |
| `NPU_COMPILER_TYPE` | String | `DRIVER` | `PREFER_PLUGIN` | The NPU compiler: `DRIVER` (in the NPU driver), `PLUGIN` (in OpenVINO) or `PREFER_PLUGIN`. |
| `NPUW_CACHE_DIR` | String | the value of `GGML_OPENVINO_CACHE_DIR` | empty | Directory for the compiled parts. |

Graphs without a KV cache, such as an image encoder or an embedding model, compile without NPUW. This variable changes their properties:

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_NPU_ENCODER_CONFIG` | NPU | `KEY=VALUE,...` | not set | Plugin properties for the graphs without a KV cache only, for example `NPU_COMPILER_TYPE=PLUGIN`. |

Notes:

- `NPU_COMPILER_TYPE=PREFER_PLUGIN` uses `PLUGIN` when it is available, `DRIVER` if not.
- `NPU_COMPILER_TYPE`: models with `GATED_DELTA_NET` layers (Qwen3.5) compile with `PLUGIN` unless the user sets this property.
- `GGML_OPENVINO_CACHE_DIR` sets only `NPUW_CACHE_DIR` on the NPU, and the backend keeps the default `CACHE_MODE`. With `CACHE_MODE=OPTIMIZE_SIZE`, the NPU plugin compiles the NPUW parts with weights separation, which fails for them.
- With `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`: no `CACHE_DIR` and no `CACHE_MODE`, `ENABLE_WEIGHTLESS=YES` at compilation, and `NPUW_WEIGHTS_BANK` names a bank of the model (`ggml-wl-model-<fingerprint>` or `ggml-wl-shared-<fingerprints>`). This overrides the same properties in `GGML_OPENVINO_NPU_CONFIG`.
- Graphs without a KV cache:
  - With fewer than 20 attention layers (such as the Gemma 4 vision encoder), they compile without NPUW.
  - With 20 or more (such as the encoder of Whisper medium or large, bge-m3 and embeddinggemma), they compile with NPUW, which shortens the first load. `GGML_OPENVINO_NPU_ENCODER_CONFIG=NPU_USE_NPUW=NO` turns it off.
  - `GGML_OPENVINO_NPU_ENCODER_CONFIG` (`KEY=VALUE,...`) applies only to these graphs, not to the language model. For example, `GGML_OPENVINO_NPU_ENCODER_CONFIG=NPU_COMPILER_TYPE=PLUGIN` changes the encoder compiler.
- Compiled model cache on the NPU: see [NPU: gemma-4 E2B example](COOKBOOK.md#npu-gemma-4-e2b-example).

Graphs with a MoE block (softmax router and SwiGLU experts, translated into the batched form that NPUW recognizes) also get the properties below, and `NPUW_UNFOLD_IREQS=NO`. They make NPUW run only the routed experts, with the router on the host (the `HOST_ROUTED` mode of `NPUW_LLM_*_MOE_HINT`). `GGML_OPENVINO_NPU_CONFIG` can change them. The decode graph with `GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED=1` is an exception: see its note in [Experimental options](#experimental-options).

| Property | Type | Backend default | OpenVINO default | Description |
|---|---|---|---|---|
| `NPUW_ONLINE_PIPELINE` | String | `REP` | `REG` | Partitioning pipeline. `REP` finds the repeating blocks, which the MoE support needs. |
| `NPUW_ONLINE_ISOLATE` | String | `MOE` added | empty | Isolate the experts into their own functions. Added to a value that is already set. |
| `NPUW_ONLINE_KEEP_BLOCKS_TAGGED` | String | `expert` added | empty | Keep the isolated experts even below the repeating-block threshold. |
| `NPUW_ONLINE_KEEP_BLOCK_SIZE` | Integer | `4` | `10` | Smallest repeating block that is kept. |
| `NPUW_MOE_TOKEN_CHUNK_SIZE` | Integer | `0`, or `64` with a cache | `0` | Tokens per expert call in prefill, from `GGML_OPENVINO_NPU_MOE_TOKEN_CHUNK`. `0` compiles 8 sizes (16 to 512) and picks one per call; a positive value compiles one size, which uses less memory. |
| `NPUW_MOE_POOL_SIZE` | Integer | `0` | `8` | Infer requests per MoE layer kept for decode, each bound to a set of experts. |

Notes:

- `NPUW_MOE_POOL_SIZE`: with 40 MoE layers, the OpenVINO default of 8 fills the NPU memory of a 32 GB system and the load hangs.

Other properties for `GGML_OPENVINO_NPU_CONFIG`. The backend does not set them, except in the cases that the notes name.

| Property | Type | Backend default | OpenVINO default | Description |
|---|---|---|---|---|
| `COMPILATION_NUM_THREADS` | Integer | unset | number of CPU cores | Threads of the NPU compiler. |
| `LOG_LEVEL` | String | unset | `LOG_ERROR` | Log level of the NPU plugin, for example `LOG_INFO`. |
| `NPUW_LLM_GENERATE_HINT` | String | unset | `FAST_COMPILE` | Properties of the decode graph, as in the NPUW LLM pipeline. `BEST_PERF`: `NPUW_ONLINE_PIPELINE=NONE`. See the notes. |
| `NPUW_UNFOLD_IREQS` | Boolean | unset, see the notes | `NO` | One infer request for each part, also for repeating blocks. |

Notes:

- `NPUW_LLM_GENERATE_HINT`: the backend removes it from the properties and sets the decode graph properties that it selects. The prefill graph does not change. A property that `GGML_OPENVINO_NPU_CONFIG` sets wins. The decode graph of a MoE model keeps its properties (`NPUW_ONLINE_PIPELINE=REP`). The backend takes `BEST_PERF` only and ignores other values with a warning. Without the hint, the decode graph keeps the backend properties. With `BEST_PERF`, the compilation of the decode graphs takes longer, more with a larger context.
- `NPUW_UNFOLD_IREQS`: the backend sets it in these cases. `NO` on graphs with a MoE block. `YES` on the decode graph with `GGML_OPENVINO_NPU_DECODE_UNFOLD=1`, and on the decode graph of a MoE model with `GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED=1`. A value from `GGML_OPENVINO_NPU_CONFIG` or `GGML_OPENVINO_NPUW_UNFOLD_IREQS` wins.
- `NPUW_FUNCALL_ASYNC`: on Qwen3.6-35B-A3B the pipeline can make the decode faster and the prefill of a long prompt slower, so the prefill graph of a MoE model compiles with `NO` and the decode graph keeps `YES`. `NPUW_FUNCALL_ASYNC` in `GGML_OPENVINO_NPU_CONFIG` sets both graphs. The setting is part of the model cache key.
- All NPU properties: [OpenVINO NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html).
- `NPUW_*` options, with type and default: `src/plugins/intel_npu/src/al/include/intel_npu/config/npuw_option_defs.inc` in the OpenVINO source.
- To list the properties of the installed plugin, use the OpenVINO `hello_query_device` sample: see [Profiling and debug dumps](COOKBOOK.md#profiling-and-debug-dumps).

### GPU and CPU plugin properties

GPU and CPU: the backend sets no property, except:

- `CACHE_DIR` and `CACHE_MODE=OPTIMIZE_SIZE` when `GGML_OPENVINO_CACHE_DIR` is set.
- With `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR`: no `CACHE_DIR`, and `CACHE_MODE=OPTIMIZE_SPEED`. This overrides the same properties in `GGML_OPENVINO_GPU_CONFIG` and `GGML_OPENVINO_CPU_CONFIG`.
- The properties in [All devices](#all-devices).

All properties: [OpenVINO GPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html), [OpenVINO CPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html).

## Older variable names

Each of these variables sets one NPU property. They still work. `GGML_OPENVINO_NPU_CONFIG` sets the same properties and takes precedence when both are set. For example, `GGML_OPENVINO_NPU_CONFIG="COMPILATION_NUM_THREADS=4"` and `GGML_OPENVINO_COMPILATION_NUM_THREADS=4` do the same. Use `GGML_OPENVINO_NPU_CONFIG`.

| Variable | Device | Type | Default | Description |
|---|---|---|---|---|
| `GGML_OPENVINO_COMPILATION_NUM_THREADS` | NPU | String | number of CPU cores | Sets `COMPILATION_NUM_THREADS`. |
| `GGML_OPENVINO_NPU_COMPILE_CONFIG` | NPU | String | unset | Sets `NPU_COMPILATION_MODE_PARAMS`. |
| `GGML_OPENVINO_NPU_COMPILER_TYPE` | NPU | String | `DRIVER`, see [NPU plugin properties](#npu-plugin-properties) | Sets `NPU_COMPILER_TYPE`. |
| `GGML_OPENVINO_NPUW_FUNCALL_FOR_ALL` | NPU | String | `YES` | Sets `NPUW_FUNCALL_FOR_ALL`. |
| `GGML_OPENVINO_NPUW_UNFOLD_IREQS` | NPU | String | unset, see [NPU plugin properties](#npu-plugin-properties) | Sets `NPUW_UNFOLD_IREQS`. |

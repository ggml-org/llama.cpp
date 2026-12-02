# Qwen recurrent cache on GPU

The default Qwen3.5/Qwen3.6 MTP path uses pending-token replay, dynamic stateless execution and stable pure-top-k sampling. When MTP discards a suffix, the next batch replays the retained tokens before it processes new tokens.

- Applies to `qwen35` and `qwen35moe`, with one or multiple slots.
- Reference model: the UD Qwen3.6-35B-A3B MTP GGUF model file.
- Setup: `GGML_OPENVINO_DEVICE=GPU` and the documented requantization policy ([Qwen MTP](README.md#qwen-mtp)).
- The matching GPU plugin structurally fuses complete replay groups into its internal convolution and Gated Delta Net ops.

Contents:

- [Buffer ownership and operation boundaries](#buffer-ownership-and-operation-boundaries)
- [Replay graph contract](#replay-graph-contract)
- [Convolution cache stores](#convolution-cache-stores)
- [Attention KV layout](#attention-kv-layout)
- [Stable MTP sampling](#stable-mtp-sampling)
- [Validation](#validation)
- [Debugging and source map](#debugging-and-source-map)

## Buffer ownership and operation boundaries

| State | Storage and lifetime | Update path |
|---|---|---|
| Attention K/V | Full caller-owned USM allocation, sized by context and KV layout | Native stateless KV fusion when eligible; SDPA consumes the live prefix |
| Convolution `cache_r` | Caller-owned USM row bank with history and pending columns | Fused reset, original-row gather/reorder, convolution and ordered history/pending writes |
| GDN `cache_s`, `cache_spk`, `cache_spv`, `cache_spgb` | Caller-owned USM row banks with committed state and pending token inputs | Fused reset, original-row gather/reorder, GDN and ordered state/pending writes |
| Runtime controls | Reused USM host storage on GPU | Row maps, offsets and write controls remain runtime inputs |
| Protected source rows | Private device scratch | Staged before writes to protect cycles, duplicate sources and overlaps |
| Inactive sampling results | Private device-USM scratch | Discarded without touching inactive GGML output buffers |

- Recurrent-cache size depends on slot capacity and pending-token capacity.
- Each fused cache input Parameter binds a caller-owned writable allocation.

The GPU plugin uses two stages:

1. It preserves the required original rows in scratch while it applies logical reset and precision rounding.
2. It computes and performs the ordered writes.

- This order avoids overwriting a source before another destination has read it.
- Identity reorder sources need no scratch writes.
- In-place execution removes the spare full output bank, not every cache read or internal memory transaction.

| Op | Returns | Writes |
|---|---|---|
| `RecurrentConvCacheReplayUpdate` | Convolution `[1,B,T,C]` | History and pending columns |
| `RecurrentGatedDeltaNetReplayUpdate` | Attention | Committed state and pending K, V, gate and beta |

Both kernels write their cache inputs directly.

## Replay graph contract

Graph selection:

- Qwen selects the recurrent graph when the target context is created.
- `n_rs_seq=0` selects the ordinary graph.
- With `--spec-type draft-mtp` and a positive draft limit, `n_rs_seq` is the draft limit, and `rs_replay` selects the replay graph even for a fresh prefill.
- Both forms use `GGML_OP_GATED_DELTA_NET`. The replay form sets `op_params[1]` to the pending-token capacity and adds inputs for pending K, V, gate/beta and the per-sequence replay count.
- A fresh prompt supplies a replay count of zero.
- Prefill microbatches longer than `n_rs_seq + 1` tokens per sequence commit their final state.
- The unfused OpenVINO graph processes current tokens in a `Loop` and uses a bounded unrolled recurrence for the retained prefix.

Standard-op graph and `Assign` sinks:

- The backend emits a standard-op graph for each complete dynamic stateless replay group.
- The computation feeds later layers, and the updated banks feed standard `Assign` sinks.
- Fusion requires each bank to be a direct FP32 `Parameter` of shape `[1, 1, slots, features]`, backed by caller-owned writable GPU USM.
- The backend opts each bank into in-place fusion by giving its sink the variable ID `__ggml_replay_cache_<Parameter friendly name>`.

GPU fusion:

- The GPU plugin requires the transformed model to preserve its `Result` count. Sinks express writeback separately from that output interface.
- The pass can replace the computation and remove its matched sinks and variables while keeping the Results. The internal op then writes through the original input binding. This avoids the GPU runtime changes that would be needed to alias a cache output to its input.
- The variable ID supplies the write permission. `RecurrentReplayFusion` still matches the computation, row controls, reset, reordering and writeback structure, and requires exclusive bank readers and a live computation output.
- The kernel checks for overlapping buffer ranges.

Writeback without fusion:

- When a sink remains, including on a GPU plugin without this pass, llama.cpp uses `query_state()` to find it and copies its state to the original GGML bank after inference.
- Mixed-precision execution of that graph can round bank values.

Source of the replay pattern:

- The backend builds the graph in [`openvino/op/recurrent_replay_graph.hpp`](../openvino/op/recurrent_replay_graph.hpp).
- The GPU matcher in `src/plugins/intel_gpu/src/plugin/transformations/recurrent_replay_fusion.cpp` compares it to a reference built from the OpenVINO copy of `recurrent_replay_graph.hpp` in the same directory.

When upstream modeling changes the GGML graph:

1. Adapt the backend recognition and check what it emits.
2. If the emitted replay pattern or its semantics change, update the reference and the relevant matcher and kernel logic with the translation.
3. Verify that the graph still fuses and that the standard-op writeback still works.

## Convolution cache stores

- The structural replay graph gathers history using the retained-token count, concatenates live input, and uses one grouped convolution.
- A slice selects history and pending columns for the next batch.
- `ScatterNDUpdate` produces the updated bank for the `Assign` sink.
- Row maps, replay counts and reset rows are runtime inputs.

## Attention KV layout

| Variable | Default | Scope | Description |
|---|---|---|---|
| `GGML_OPENVINO_ENABLE_KV_4D` | On with OpenVINO 2026.5 or later | GPU | Eligible native stateless in-place attention updates |
| `GGML_OPENVINO_KV_SLICE` | `1` | Dynamic CPU and GPU; static NPU | Binding switch on dynamic CPU and GPU; base of the compiled KV windows on static NPU |
| `GGML_OPENVINO_GPU_KV_ROUND_UP` | `1` | Dynamic stateless GPU | Attended-width rounding |

`GGML_OPENVINO_ENABLE_KV_4D`:

- Uses the upstream stateless in-place attention KV update pattern where eligible. It binds full-capacity cache tensors and lets the GPU fusion expose the live prefix to attention.
- `0` turns it off. `1` turns it on with older OpenVINO versions.
- The current eligibility covers one physical stream, including unified KV.
- Explicit split multi-slot KV keeps the full-cache path and can be much slower, even with only one active slot.
- It does not change recurrent cache handling.
- Use `--kv-unified` for multi-slot OV GPU serving. Unified KV enables this in-place attention update.

`GGML_OPENVINO_KV_SLICE` on dynamic CPU and GPU:

- Eligible root: a contiguous ordinary attention K/V root with one allocated stream, one active sequence at offset zero, and no sliding-window attention. For it, the backend binds a view of the allocation sized to the attended prefix.
- Recurrent convolution/GDN caches and their rollback snapshots always keep their full stored row bank. Sliding-window attention and other layouts use the full binding.
- The 4-D in-place attention path binds the full allocation first and exposes the attended prefix inside the graph.
- Dynamic compiled blobs can accept either eligible binding, so the value can differ between cache population and cache-only runs.

`GGML_OPENVINO_KV_SLICE` on static NPU:

- Selects the base of the compiled KV windows. The default base is 1024; an explicit multiple of 256 changes it.
- The window is the smallest `base * 2^k` that covers the attended length, capped by the context.

`GGML_OPENVINO_GPU_KV_ROUND_UP` on dynamic stateless GPU:

- Controls the attended width separately from prefix binding.
- `0`: the decoder uses the GGML mask width. Ordinary GGML attention KV already pads it in steps of 256 rows.
- `1` (default): power-of-two windows when the graph input has more than 16 tokens, and coarser aligned steps for smaller batches. The step starts at 256 rows and doubles whenever the width reaches eight times the current step.
- Example: at 33,024 GGML rows, the added rounding can expand attention to 40,960 rows for decode or 65,536 for a larger prefill input, subject to the context cap.
- Added mask columns contain negative infinity.

## Stable MTP sampling

The fixed sampling interface, the handling of inactive slots and the reuse of compiled draft models are in [MTP-SAMPLING-GRAPH.md](MTP-SAMPLING-GRAPH.md).

## Validation

- Validation checks the convolution bank that the caller mutated against the expected reset, reorder and history writes.
- The four-layer Qwen3.6 model exercises replay at one and four active sequences.

## Debugging and source map

Backend files, relative to `ggml/src/ggml-openvino/`, and OpenVINO GPU plugin parts:

| File | Content |
|---|---|
| `ggml-decoder.cpp` | Dynamic dimensions, control inputs, output names and the `cgraph_ov.txt` dump |
| `utils.cpp` | Compute-branch filtering, compiled reuse and input/output binding |
| `openvino/recurrent_replay_fusion.cpp` | GGML group recognition and standard-op replay translation |
| `openvino/translate_session.cpp` | Runtime sampling aliases and model construction |
| OV `recurrent_replay_fusion.cpp` and `recurrent_cache_replay` | Structural matching, writable-input validation, source staging and GPU computation |

`GGML_OPENVINO_DUMP_CGRAPH=1`:

- Dumps the raw graph before filtering, with COMPUTE/OUTPUT flags and byte offsets.
- Overwrites `cgraph_ov.txt` on each call.
- Enable dumps only for diagnosis. Use the captured examples for a static view.

Profiling:

- GPU profiles and OpenCL copy traces add overhead.
- The lack of an explicit copy call does not prove zero traffic inside a kernel.

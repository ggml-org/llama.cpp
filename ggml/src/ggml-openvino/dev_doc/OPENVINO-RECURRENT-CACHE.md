# Qwen recurrent cache on GPU

The default Qwen3.5/Qwen3.6 MTP path uses pending-token replay, dynamic stateless execution and stable pure-top-k sampling. When MTP discards a suffix, the next batch replays the retained tokens before it processes new tokens.

- The backend finds replay groups by graph structure. It is validated with `qwen35` and `qwen35moe`, with one or more slots.
- Reference model: the UD (Unsloth Dynamic) Qwen3.6-35B-A3B MTP GGUF model file.
- Setup: `GGML_OPENVINO_DEVICE=GPU` and the documented requantization policy ([Qwen MTP](README.md#qwen-mtp)).
- The matching GPU plugin structurally fuses complete replay groups into its internal convolution and Gated Delta Net ops.
- Attention KV binding (`GGML_OPENVINO_ENABLE_KV_4D`, `GGML_OPENVINO_KV_SLICE`, `GGML_OPENVINO_GPU_KV_ROUND_UP`): [KV cache binding](README.md#kv-cache-binding).
- Backend files: [Source layout](README.md#source-layout). MTP sampling: [MTP-SAMPLING-GRAPH.md](MTP-SAMPLING-GRAPH.md).

Contents:

- [Buffer ownership and operation boundaries](#buffer-ownership-and-operation-boundaries)
- [Replay graph contract](#replay-graph-contract)
- [Convolution cache stores](#convolution-cache-stores)
- [Debugging and profiling](#debugging-and-profiling)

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

- The llama context selects the replay graph when it is created.
- `n_rs_seq=0` selects the ordinary graph.
- With `--spec-type draft-mtp` and a positive draft limit, `n_rs_seq` is the draft limit, and `rs_replay` selects the replay graph even for a fresh prefill.
- Both forms use `GGML_OP_GATED_DELTA_NET`. The replay form sets `op_params[1]` to the pending-token capacity and adds inputs for pending K, V, gate/beta and the per-sequence replay count. `op_params[2]` holds the keep flag.
- A fresh prompt supplies a replay count of zero.
- A ubatch commits its final state when it has one token, or more than `n_rs_seq + 1` tokens, per sequence. Other ubatches stay pending.
- The unfused OpenVINO graph processes current tokens in a `Loop` and uses a bounded unrolled recurrence for the retained prefix.

Standard-op graph and `Assign` sinks:

- The backend emits the replay graph only on GPU, for a dynamic, stateless graph that is not split. `GGML_OPENVINO_DISABLE_FUSED_RECURRENCE=1` turns it off. In all other cases, another GGML backend runs the replay ops.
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
- The backend keeps the replay subgraph, its `Loop` body and its bank inputs in FP32 under the GPU f16 inference hint.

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

## Debugging and profiling

- `GGML_OPENVINO_DUMP_CGRAPH=1` also logs the number of convolution and GDN replay groups. For annotated dumps, see [Reading graph dumps](MTP-SAMPLING-GRAPH.md#reading-graph-dumps).
- `test-backend-ops` does not cover the OpenVINO replay path. Its replay cases have no recurrent cache banks, so the backend rejects them. Check replay with a Qwen3.5 or Qwen3.6 MTP model at one and four active sequences.
- GPU profiles and OpenCL copy traces add overhead.
- The lack of an explicit copy call does not prove zero traffic inside a kernel.

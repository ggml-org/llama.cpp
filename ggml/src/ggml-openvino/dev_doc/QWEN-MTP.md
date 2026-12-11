# Qwen MTP and recurrent replay

This page covers how the OpenVINO backend runs Qwen3.5/Qwen3.6 multi-token prediction (MTP): recurrent replay on the GPU and the multi-slot draft sampling graph. Commands: [Speculative decoding](COOKBOOK.md#speculative-decoding). Terms: [Glossary](README.md#glossary).

- The default Qwen3.5/Qwen3.6 MTP path uses pending-token replay, dynamic stateless execution and stable pure-top-k sampling.
- When MTP discards a suffix, the next batch replays the retained tokens before it processes new tokens.
- The backend finds replay groups by graph structure. It is validated with `qwen35` and `qwen35moe`, with one or more slots.
- Reference model: the [UD](README.md#glossary) Qwen3.6-35B-A3B MTP GGUF model file.
- Attention KV binding (`GGML_OPENVINO_ENABLE_KV_4D`, `GGML_OPENVINO_KV_SLICE`, `GGML_OPENVINO_GPU_KV_ROUND_UP`): [KV cache binding](README.md#kv-cache-binding).
- Backend files: [Source layout](README.md#source-layout).

Contents:

- [Requirements](#requirements)
- [Replay graph selection](#replay-graph-selection)
- [Buffer ownership and operation boundaries](#buffer-ownership-and-operation-boundaries)
- [Replay graph contract](#replay-graph-contract)
- [Convolution cache stores](#convolution-cache-stores)
- [GPU replay fusion](#gpu-replay-fusion)
- [Standalone GPU replay](#standalone-gpu-replay)
- [Plain GDN on PagedGatedDeltaNet](#plain-gdn-on-pagedgateddeltanet)
- [Stable multi-slot draft sampling](#stable-multi-slot-draft-sampling)
- [Compiled models and the cache](#compiled-models-and-the-cache)
- [Testing and profiling](#testing-and-profiling)

## Requirements

- A GGUF model file that contains MTP weights.
- OpenVINO runs the replay only on the GPU, with dynamic stateless execution (`GGML_OPENVINO_DEVICE=GPU`). On the CPU and the NPU, the ggml CPU backend runs the replay ops. See [Replay graph contract](#replay-graph-contract).
- For several slots, the unified KV cache (`--kv-unified`) is the recommended layout. See [KV cache binding](README.md#kv-cache-binding).
- The recommended weight layout for Qwen3.6-35B-A3B Q4_K_M: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning).

## Replay graph selection

- The llama context selects the replay graph when it is created.
- `n_rs_seq=0` selects the ordinary graph.
- With `--spec-type draft-mtp` and a positive draft limit, `n_rs_seq` is the draft limit, and `rs_replay` selects the replay graph even for a fresh prefill.
- Both forms use `GGML_OP_GATED_DELTA_NET`. The replay form sets `op_params[1]` to the pending-token capacity and adds inputs for pending K, V, gate/beta and the per-sequence replay count. `op_params[2]` holds the keep flag.
- A fresh prompt supplies a replay count of zero.
- A ubatch commits its final state when it has one token, or more than `n_rs_seq + 1` tokens, per sequence. Other ubatches stay pending.
- The unfused OpenVINO graph processes current tokens in a `Loop` and uses a bounded unrolled recurrence for the retained prefix.

## Buffer ownership and operation boundaries

The table shows where each state lives on the GPU and how the fused path updates it.

| State | Storage and lifetime | Update path |
|---|---|---|
| Attention K/V | Full caller-owned USM allocation, sized by context and KV layout | Native stateless KV fusion when eligible; SDPA reads the live prefix |
| Convolution `cache_r` | Caller-owned USM bank: history and pending columns | Fused reset, original-row gather/reorder, convolution, ordered writes |
| GDN `cache_s`, `cache_sp*` | Caller-owned USM banks: committed state, pending token inputs | Fused reset, original-row gather/reorder, GDN, ordered writes |
| Runtime controls | Reused USM host storage on GPU | Row maps, offsets and write controls remain runtime inputs |
| Protected source rows | Private device scratch | Staged before writes to protect cycles, duplicate sources and overlaps |
| Inactive sampling results | Private device-USM scratch | Discarded without touching inactive GGML output buffers |

- The GDN pending banks are `cache_spk`, `cache_spv` and `cache_spgb` (pending K, V, gate and beta).
- Ordered writes: history and pending columns for the convolution; committed state and pending K, V, gate and beta for GDN.
- Recurrent-cache size depends on slot capacity and pending-token capacity.
- Each fused cache input Parameter binds a caller-owned writable allocation.

The GPU plugin pass emits two internal ops. They exist only with a matching OpenVINO GPU plugin build (see [GPU replay fusion](#gpu-replay-fusion)).

| Op | Returns | Writes |
|---|---|---|
| `RecurrentConvCacheReplayUpdate` | Convolution `[1,B,T,C]` | History and pending columns |
| `RecurrentGatedDeltaNetReplayUpdate` | Attention | Committed state and pending K, V, gate and beta |

- Both kernels write their cache inputs directly.

## Replay graph contract

The backend emits the replay graph only on GPU, for a dynamic, stateless graph that is not split. On other devices, and on the static or stateful path, `supports_replay_cache_banks()` (`ggml-openvino.cpp`) rejects the replay ops and their cache stores, and another GGML backend runs them. A split graph with a replay `GATED_DELTA_NET` fails in translation ("GATED_DELTA_NET replay requires a complete recurrent cache group"). `GGML_OPENVINO_DISABLE_FUSED_RECURRENCE=1` turns the replay translation off ([Switches for default optimizations](OpenVINO-ENV-VARS.md#switches-for-default-optimizations)).

Standard-op graph and `Assign` sinks:

- `RecurrentReplayFusion` (`openvino/recurrent_replay_fusion.cpp`) recognizes the GGML replay groups and translates them with standard OpenVINO ops.
- The computation feeds later layers, and the updated banks feed standard `Assign` sinks.
- Fusion requires each bank to be a direct FP32 `Parameter` of shape `[1, 1, slots, features]`, backed by caller-owned writable GPU USM.
- The backend opts each bank into in-place fusion by giving its sink the variable ID `__ggml_replay_cache_<Parameter friendly name>`.
- The backend keeps the replay subgraph, its `Loop` body and its bank inputs in FP32 under the GPU f16 inference hint.

Writeback without fusion:

- When a sink remains, for example on a GPU plugin without the fusion pass, the backend finds it with `query_state()` after compilation or import (`utils.cpp`).
- After each inference, the backend copies that state to the original GGML bank.

Source of the replay pattern:

- The backend builds the graph in [`openvino/op/recurrent_replay_graph.hpp`](../openvino/op/recurrent_replay_graph.hpp).
- The GPU plugin pass compares it to a reference built from the OpenVINO copy of `recurrent_replay_graph.hpp`. Keep the two copies in sync.

When upstream modeling changes the GGML graph:

1. Adapt the backend recognition and check what it emits.
2. If the emitted replay pattern or its semantics change, update the reference and the relevant matcher and kernel logic with the translation.
3. Verify that the graph still fuses and that the standard-op writeback still works.

## Convolution cache stores

- The structural replay graph gathers history using the retained-token count, concatenates live input, and uses one grouped convolution.
- A slice selects history and pending columns for the next batch.
- `ScatterNDUpdate` produces the updated bank for the `Assign` sink.
- Row maps, replay counts and reset rows are runtime inputs.

## GPU replay fusion

The fusion needs a matching OpenVINO GPU plugin build. Without it, the standard-op replay graph and the `query_state()` writeback run. On this page, "the GPU plugin pass" is the OpenVINO transformation, and `RecurrentReplayFusion` is the backend class.

- The GPU plugin pass structurally fuses complete replay groups into its internal convolution and GDN ops.
- The GPU plugin requires the transformed model to preserve its `Result` count. Sinks express writeback separately from that output interface.
- The pass can replace the computation and remove its matched sinks and variables while keeping the Results. The internal op then writes through the original input binding. This avoids the GPU runtime changes that would be needed to alias a cache output to its input.
- The variable ID supplies the write permission. The pass still matches the computation, row controls, reset, reordering and writeback structure. It also requires exclusive bank readers and a live computation output.
- The kernel checks for overlapping buffer ranges.

The fused GPU computation uses two stages:

1. It preserves the required original rows in scratch while it applies logical reset and precision rounding.
2. It computes and performs the ordered writes.

- This order avoids overwriting a source before another destination has read it.
- Identity reorder sources need no scratch writes.
- In-place execution removes the spare full output bank, not every cache read or internal memory transaction.

## Standalone GPU replay

Set `GGML_OPENVINO_STANDALONE_REPLAY=1` to test standalone replay on a compatible GPU build. Configure llama.cpp with `-DGGML_OPENVINO_REPLAY_DEV_HEADERS=<OpenVINO source>/src/core/dev_api` and use the OpenVINO runtime built with the two replay ops. The standard replay graph remains the fallback for groups without compatible, contiguous remote banks or when the backend was built without these headers.

| Op | Inputs | Outputs |
|---|---|---|
| `GatedDeltaNetReplay` | Normalized Q/K, V, gate, beta, committed state, pending K/V/gate/beta, replay counts, commit flag | Current attention and next committed state |
| `CausalConv1DReplay` | Current tokens, weights, history with pending tokens, replay counts, commit flag | Convolution and next history window |

Each op consumes only the rows for the active batch. The replay count selects the retained prefix for each sequence. The commit flag selects state or history after the live tokens or after the retained prefix. The graph keeps Q/K normalization, pending gate/beta unpacking and pending writes outside the ops. GDN uses the interleaved head mapping for GGML.

Before inference the backend enqueues resets, active input staging and inactive row moves on the shared in-order GPU queue. It binds contiguous input rows directly where the read is safe. Scratch protects overlapping or non-contiguous inputs and one scratch row breaks cycles in the inactive row moves.

The graph assembles the updated active rows and binds each bank Result to the destination slice of the GGML USM bank. The GPU plugin can still materialize its internal output and copy it to the bound slice before `infer()` returns. For GDN state the source is output 1. For convolution it is the `Concat` of next history and pending columns. Pending K/V and gate/beta have their own active-row outputs.

The remaining writeback optimization is generic GPU output binding through layout-preserving views, including the actual producer output index. Propagating the user's USM binding to that producer could remove the active-row copy where shape, layout and buffer lifetimes permit it. Exact state input/output alias needs a separate safety check. The convolution kernel reads history across workgroups, so overlapping history must be protected before writing the updated row.

## Plain GDN on PagedGatedDeltaNet

Without replay (`n_rs_seq=0`), a dynamic stateless GPU graph that is not split runs each `GGML_OP_GATED_DELTA_NET` whose state is one recurrent cache cell per sequence as the existing `ov::op::internal::PagedGatedDeltaNet`, the op that OpenVINO GenAI uses for linear attention:

- The state table is the cache bank itself, a caller-owned GPU USM `Parameter`. A cell (`[H_v, S_v, S_k]`, `S_k` contiguous) is one row of the table, so no transpose is needed.
- Sequence `s` reads and writes row `head + s` (`block_indices = [head + s, head + s]`, `cache_interval = 0`). `head` is the runtime input `rs_slot_begin_<state write-back>`. The bank is no longer a model output.
- Before the inference, `prepare_paged_gdn_banks()` (`openvino/paged_gdn_fusion.cpp`) clears the reset cells. When `s_copy` is not the identity, it reads the source cells into a host buffer and writes them to cells `head` to `head + n - 1`, where `n` is the length of `s_copy`. All sources are read before any cell is written, as in GGML.
- The op keeps the table in FP32: f16 conversion is disabled on the node and the table input is precision-sensitive. A converted copy would receive the update instead of the cache.
- The convolution state keeps the standard-op path: `PagedCausalConv1D` stores `K` columns per channel, the GGML cell `K - 1`.

It needs a GPU plugin with `PagedGatedDeltaNet` (queried once). `GGML_OPENVINO_DISABLE_PAGED_GDN=1` turns it off.

## Stable multi-slot draft sampling

The MTP draft graph keeps the same node names and candidate-output ports for every subset of active slots, so one compiled draft model serves all subsets.

### Sampler behavior

- The MTP draft (`--spec-type draft-mtp`) samples with a backend chain of one top-k sampler (k = 10). Draft backend sampling is on by default. If the backend rejects the chain, llama.cpp uses the CPU sampler for that sequence.
- Dynamic stateless execution keeps the sampling branches for every configured slot and output row, including inactive branches.
- In dynamic execution, one packed `sampling_rows` input selects the logits rows at runtime.
- Graph node names and candidate-output ports stay fixed. A change of the active subset of four slots therefore reuses the same compiled draft model, instead of creating up to 15 variants.
- Active candidate IDs and scores are written to the normal GGML outputs.
- Inactive branches read row 0 (the padding row when there are no logits) and write to private scratch (see [Buffer ownership and operation boundaries](#buffer-ownership-and-operation-boundaries)). They do not change sampler state or acceptance.
- The backend does not change the original cgraph or execute inactive stateful sampler chains.
- Only the small sampling branches stay at configured capacity. The MTP layer and the output projection process only the N active rows.
- The top-k computations stay separate per branch, not yet one batched TopK. This trades some extra sampling work for a stable graph interface.
- Only a pure top-k chain keeps its inactive branches: VIEW, two Reshapes, TopK and GET_ROWS, with no other reader (`get_compute_graph()` in `utils.cpp`). Other chains drop the branches that have no COMPUTE flag. Static (NPU) and stateful execution drop them for every chain.

### Graph layout

The node indices and counts below are from an example capture: the UD Qwen3.6-35B-A3B model in cache-only mode, four slots, context 8192 and `--spec-draft-n-max 2`. Other models and settings give other numbers.

- The captured draft graph contains 107 nodes regardless of which of the four slots are active.
- It is the single MTP attention/MoE layer, not the recurrent trunk.
- Two speculative tokens require two consecutive draft calls, batched over the active slots.

```text
MTP token IDs + input hidden state
             |
  0-84: MTP layer and normalization, N active slots
             |
     85: logits [248320, N]
     86: PAD adds one safe row
             |
             +-- 87-91:   slot 0 sampling
             +-- 92-96:   slot 1 sampling
             +-- 97-101:  slot 2 sampling
             +-- 102-106: slot 3 sampling
```

- Each branch contains VIEW, two Reshapes, TopK (ten candidate IDs) and GET_ROWS (their scores).
- Ten is the candidate count, not the speculative-token count.
- The draft interface of the capture has 10 inputs and 12 outputs: eight candidate ID/score outputs, hidden state, full logits and two KV Results.

### Active slots

The table shows the same example capture for three subsets of active slots.

| Active slots | Sampling COMPUTE flags, slots 0-3 | Nodes | Packed sampling_rows |
|---|---|---:|---|
| 3 | `[0,0,0,1]` | 107 | `[0,0,0,0]` |
| 0,2 | `[1,0,1,0]` | 107 | `[0,0,1,0]` |
| All four | `[1,1,1,1]` | 107 | `[0,1,2,3]` |

- Unselected branches stay in the graph, so every active subset uses one compiled draft model.
- Packed entries follow the sorted branch names. This matches the slot order for slots 0-9.

### Runtime row selection

- All pure top-k branches remain. Their names include stable graph ordinals even when inactive.
- In dynamic execution, one int64 `sampling_rows` Parameter supplies the row indices. Static execution uses one `sampling_row_<node>` input per branch.
- The vector is not an active mask. Host-side COMPUTE flags select normal versus scratch output destinations.
- PAD provides a valid row when there are no logits.

For active slots `{0,2}`, the two logits rows belong to slots 0 and 2:

```text
sampling_rows = [0, 0, 1, 0]
slot 0 -> row 0 -> normal candidate buffers
slot 1 -> row 0 -> private scratch, ignored
slot 2 -> row 1 -> normal candidate buffers
slot 3 -> row 0 -> private scratch, ignored
```

## Compiled models and the cache

- One draft model exists per compatible graph configuration, not one compiled blob for the whole server. One compatible draft graph is shared across active subsets.
- `graph_key` (the key of each backend context) and the dynamic fingerprint (the blob key) leave out the COMPUTE flags, so all active subsets use one compiled draft model.
- `compiled_graph_key()` holds the node flags, including COMPUTE. It is the shared in-process key without a cache directory, and for a graph that does not match the dynamic entry. Split graphs get no shared key. Its disk-cache form names the exact disk entry. A change of the active subset hits `graph_key` first.
- The trunk and other graph stages still have their own entries. Genuinely different graph stages and configurations remain separate.
- Different sampler configurations, recurrent capacities, rollback modes or incompatible KV layouts can require additional models.
- Graphs with the replay interface get their own cache entries, because the interface replaces the bank Results with `Assign` sinks (an extra `extra_cfg` term in `utils.cpp`).
- The standalone interface has its own cache key and uses active-row Results. Regenerate blobs when switching the replay interface.
- Cache-only mode still requires initial preparation: prepare compatible blobs once, then use cache-only mode. A change of the active subset needs no extra preparation.
- The first import and runtime preparation still have a cost.
- Cache internals: [Compiled model cache](README.md#compiled-model-cache).

## Testing and profiling

- `GGML_OPENVINO_DUMP_CGRAPH=1` also logs the number of convolution and GDN replay groups (`replay fusion: <n> convolution, <m> GDN groups`) when it converts a graph. An import or a `graph_key` hit logs nothing. The line has the INFO level, so llama-cli needs `-lv 4`. To read the dump, see [Reading graph dumps](README.md#reading-graph-dumps).
- `test-backend-ops` does not cover the OpenVINO replay path. Its replay cases have no recurrent cache banks, so the backend rejects them. To check replay with an MTP model, see [Speculative decoding](COOKBOOK.md#speculative-decoding).
- GPU profiles and OpenCL copy traces add overhead.
- The lack of an explicit copy call does not prove zero traffic inside a kernel.

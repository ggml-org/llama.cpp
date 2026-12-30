# Qwen MTP and recurrent replay

This page covers how the OpenVINO backend runs Qwen3.5/Qwen3.6 multi-token prediction (MTP): recurrent replay on CPU and GPU and the multi-slot draft sampling graph. Commands: [Speculative decoding](COOKBOOK.md#speculative-decoding). Terms: [Glossary](README.md#glossary).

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
- [Paired GDN replay](#paired-gdn-replay)
- [Plain GDN on PagedGatedDeltaNet](#plain-gdn-on-pagedgateddeltanet)
- [Stable multi-slot draft sampling](#stable-multi-slot-draft-sampling)
- [Compiled models and the cache](#compiled-models-and-the-cache)
- [Testing and profiling](#testing-and-profiling)

## Requirements

- A GGUF model file that contains MTP weights.
- CPU or GPU, with dynamic stateless execution. See [Replay graph contract](#replay-graph-contract). MTP does not run on the NPU: see [Known Limitations](../../../../docs/backend/OPENVINO.md#npu).
- For several slots, the unified KV cache (`--kv-unified`) is the recommended layout. See [KV cache binding](README.md#kv-cache-binding).
- The recommended weight layout for Qwen3.6-35B-A3B Q4_K_M: [Advanced tuning](../../../../docs/backend/OPENVINO.md#advanced-tuning).

## Replay graph selection

- The llama context selects the replay graph when it is created.
- `n_rs_seq=0` selects the ordinary graph.
- With `--spec-type draft-mtp` and a positive draft limit, `n_rs_seq` is the draft limit, and `rs_replay` selects the replay graph even for a fresh prefill.
- Both forms use `GGML_OP_GATED_DELTA_NET`. The replay form sets `op_params[1]` to the pending-token capacity and adds inputs for pending K, V, gate/beta and the per-sequence replay count. `op_params[2]` holds the keep flag.
- A fresh prompt supplies a replay count of zero.
- A ubatch commits its final state when it has one token, or more than `n_rs_seq + 1` tokens, per sequence. Other ubatches stay pending.

## Buffer ownership and operation boundaries

The backend binds the active rows of the GGML recurrent banks and writes the results back to their destination slots.

| State | Storage and lifetime | Update path |
|---|---|---|
| Attention K/V | Full caller-owned allocation, sized by context and KV layout | SDPA reads the live prefix. GPU uses native stateless KV fusion when eligible |
| Convolution `cache_r` | Caller-owned bank with history and pending columns | Active rows in and out |
| GDN `cache_s`, `cache_sp*` | Caller-owned banks with committed state and pending inputs | Active rows in and out |
| Runtime controls | Host tensors with USM staging on GPU where eligible | The backend uses row maps and reset offsets. The graph reads replay counts and the keep flag |
| Protected source rows | Private host or device scratch | Staged before writes to protect cycles, duplicate sources and overlaps |
| Inactive sampling results | Private host or device scratch | Discarded without touching inactive GGML output buffers |

The GDN pending banks are `cache_spk`, `cache_spv` and `cache_spgb`. Slot capacity and pending-token capacity determine the recurrent allocation sizes.

## Replay graph contract

The backend recognizes complete GGML replay groups on dynamic stateless CPU and GPU graphs. The group must have contiguous FP32 banks and a complete set of readers and writes for each bank. `RecurrentReplayFusion` replaces the bank operations with active-row Parameters and Results. Q/K normalization and packing of the next pending inputs stay in the surrounding graph. Replay state and its computations use FP32.

The backend clears reset rows, stages inputs when required and schedules slot moves before inference. With writable GPU USM, these operations run on the shared in-order queue and the Results bind to GGML cache slices. On CPU and for GPU banks without remote bindings, the backend stages and writes back active rows through host tensors and applies the same ordered row moves.

Convolution gathers the history window selected by the replay counts and uses standard grouped convolution. Its commit flag selects the next history window, and its Result includes the pending columns.

On other devices and on the static or stateful path, `supports_replay_cache_banks()` rejects the replay group for OpenVINO. If the GGML model graph changes, use retained prefixes and mixed slots to verify that the backend still recognizes every replay group.

## Paired GDN replay

For scalar gates, the backend emits one six-input OpenVINO `GatedDeltaNet` to replay the retained prefix and a second to process the live tokens. A per-sequence mask zeros pending K, V, gate and beta after the retained prefix. The first GDN produces the replayed state and the second uses that state to compute attention and the live state. A scalar commit flag selects which state to write back. Transposes adapt the compact cache layout `[B,H,Dv,Dk]` to the standard op layout `[B,H,Dk,Dv]`.

A GPU plugin with the replay fusion pass lowers this graph to one replay kernel. The kernel skips rejected positions and reads and writes the compact layout directly. OpenVINO 2026.5.1 does not have this pass: it runs the two GDN nodes separately, with the same result. To check, see [Testing and profiling](#testing-and-profiling). For per-key gates, the backend uses arithmetic for pending replay and a `Loop` for live tokens. Both translations use compact cache bindings and keep Q/K normalization and pending-bank writeback outside the GDN computation.

On GPU with remote banks, the backend enqueues resets, active input staging and inactive row moves on the shared in-order queue. It binds contiguous input rows directly where the read is safe. At compilation or blob import, it checks that every compact GDN state Result has a replay kernel and caches the decision with the compiled model. In that case, committed state can use the same contiguous source and destination rows when no preceding move overwrites them. Scratch protects other overlapping or non-contiguous inputs and one scratch row breaks cycles in the inactive row moves.

The graph assembles the updated active rows. With remote GPU bindings, each bank Result targets the destination slice of the GGML USM bank. The GPU plugin can still materialize its internal output and copy it to the bound slice before `infer()` returns. For GDN state the source is output 1. For convolution it is the `Concat` of next history and pending columns. Pending K/V and gate/beta have their own active-row outputs.

The remaining writeback optimization is generic GPU output binding through layout-preserving views, including the actual producer output index. Propagating the user's USM binding to that producer could remove the active-row copy where shape, layout and buffer lifetimes permit it. The convolution kernel reads history across workgroups, so overlapping history must be protected before writing the updated row.

## Plain GDN on PagedGatedDeltaNet

Without replay (`n_rs_seq=0`), a dynamic stateless GPU graph that is not split runs each `GGML_OP_GATED_DELTA_NET` whose state is one recurrent cache cell per sequence as the existing `ov::op::internal::PagedGatedDeltaNet`, the op that OpenVINO GenAI uses for linear attention:

- The state table is the cache bank itself, a caller-owned GPU USM `Parameter`. A cell (`[H_v, S_v, S_k]`, `S_k` contiguous) is one row of the table, so no transpose is needed.
- Sequence `s` reads and writes row `head + s` (`block_indices = [head + s, head + s]`, `cache_interval = 0`). `head` is the runtime input `rs_slot_begin_<state write-back>`. The bank is no longer a model output.
- The infer request records which banks the translator bound for in-place GDN updates. For banks with a shared `s_copy` and reset range, the backend submits resets and row moves on the GPU queue before inference. Identity rows need no copy. Overlapping moves preserve the old sources, with one GPU scratch row for cycles. Banks outside this case use the existing host staging path.
- The op keeps the table in FP32: f16 conversion is disabled on the node and the table input is precision-sensitive. A converted copy would receive the update instead of the cache.

Ordinary convolution uses `GroupConvolution`. Eligible dynamic GPU groups bind compact history rows and write the last `K - 1` columns through active-row Results. If the GPU lacks `PagedGatedDeltaNet` or `GGML_OPENVINO_DISABLE_PAGED_GDN=1`, the same compact interface carries the rows for ordinary GDN.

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
- The compact replay graph has its own cache entry. Prepare blobs with the current backend and the runtime used for inference.
- Cache-only mode still requires initial preparation: prepare compatible blobs once, then use cache-only mode. A change of the active subset needs no extra preparation.
- The first import and runtime preparation still have a cost.
- Cache internals: [Compiled model cache](README.md#compiled-model-cache).

## Testing and profiling

- `GGML_OPENVINO_DUMP_CGRAPH=1` also logs the number of convolution and GDN replay groups (`replay fusion: <n> convolution, <m> GDN groups`) when it converts a graph. On the GPU, it also logs how many GDN replay layers the plugin fused into the replay kernel (`<n>/<m> compact GDN replay layers fused`), after a compilation or an import. `<n>` is 0 with a plugin without the replay fusion pass, such as OpenVINO 2026.5.1. An import or a `graph_key` hit does not log the group counts. The lines have the INFO level, so llama-cli needs `-lv 4`. To read the dump, see [Reading graph dumps](README.md#reading-graph-dumps).
- `test-backend-ops` does not cover the OpenVINO replay path. Its replay cases have no recurrent cache banks, so the backend rejects them. To check replay with an MTP model, see [Speculative decoding](COOKBOOK.md#speculative-decoding).
- GPU profiles and OpenCL copy traces add overhead.
- The lack of an explicit copy call does not prove zero traffic inside a kernel.

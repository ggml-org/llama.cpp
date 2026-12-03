# Stable multi-slot MTP graph

The MTP draft graph of Qwen3.5/Qwen3.6 keeps the same node names and candidate-output ports for every subset of active slots, so one compiled draft model serves all subsets.

Contents:

- [Sampler behavior](#sampler-behavior)
- [Graph layout](#graph-layout)
- [Active slots](#active-slots)
- [Runtime row selection](#runtime-row-selection)
- [Compiled models and the cache](#compiled-models-and-the-cache)
- [Reading graph dumps](#reading-graph-dumps)

## Sampler behavior

- Qwen3.5/Qwen3.6 MTP uses a pure top-k backend sampler.
- Dynamic stateless execution keeps the sampling branches for every configured slot and output row, including inactive branches.
- One packed `sampling_rows` input selects the logits rows at runtime.
- Graph node names and candidate-output ports stay fixed. A change of the active subset of four slots therefore reuses the same compiled draft model, instead of creating up to 15 variants.
- Active candidate IDs and scores are written to the normal GGML outputs.
- Inactive branches read row 0 (the padding row when there are no logits) and write to private scratch tensors (device USM on GPU). They do not change sampler state or acceptance, and do not touch inactive GGML buffers.
- The backend does not change the original cgraph or execute inactive stateful sampler chains.
- Only the small sampling branches stay at configured capacity. The expensive draft layer, the MTP layer and the output projection, processes the N active rows.
- The top-k computations stay separate per branch, not yet one batched TopK. This trades some extra sampling work for a stable graph interface.
- Other sampler chains keep their existing branch-selection behavior.

## Graph layout

The captured UD draft graph contains 107 nodes regardless of which of four slots are active.

- It is the single MTP attention/MoE layer, not the recurrent trunk.
- Two speculative tokens require two consecutive draft calls, batched over active sequences.

```text
MTP token IDs + input hidden state
             |
  0-84: MTP layer and normalization, N active sequences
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
- The observed draft interface has 10 inputs and 12 outputs: eight candidate ID/score outputs, hidden state, full logits and two KV Results.

## Active slots

| Active slots | Sampling COMPUTE flags, slots 0-3 | Raw/current nodes | Old filtered nodes | Packed sampling_rows |
|---|---|---:|---:|---|
| 3 | `[0,0,0,1]` | 107 | 92 | `[0,0,0,0]` |
| 0,2 | `[1,0,1,0]` | 107 | 97 | `[0,0,1,0]` |
| All four | `[1,1,1,1]` | 107 | 107 | `[0,1,2,3]` |

- Old counts apply the old COMPUTE filter to the captures.
- Unselected nodes remain in the raw cgraph.

<details>
<summary>Why the graph keeps inactive branches</summary>

The old COMPUTE filter removed the unselected nodes. That changed the translated topology, the slot-specific row Parameter names and the output ports; even equal-sized subsets such as `{0,1}` and `{0,2}` differed. This could trigger up to 15 draft variants, with compilation/import on first use or a missing-cache error in cache-only mode.

</details>

## Runtime row selection

- All pure top-k branches remain. Their names include stable graph ordinals even when inactive.
- One int64 `sampling_rows` Parameter supplies row indices at runtime.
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
- The trunk and other graph stages still have their own entries. Genuinely different graph stages and configurations remain separate.
- Different sampler configurations, recurrent capacities, rollback modes or incompatible KV layouts can require additional models.
- Cache-only mode still requires initial preparation: prepare compatible blobs once, then use cache-only mode. A change of the active subset needs no extra preparation.
- The first import and runtime preparation still have a cost.

## Reading graph dumps

- Dump shapes use GGML order `[width, rows, dim2, dim3]`. OpenVINO reverses it.
- `view_offs` is in bytes: one logits row occupies `248320 * 4 = 993280` bytes.
- Buffer labels describe GGML storage, not the device that executes imported GPU operations.
- Capture conditions: cache-only mode, four slots, context 8192 and the default two-token MTP settings.

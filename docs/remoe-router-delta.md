# ReMoE router delta: inference support and training recipe (Phase 8 item 1274)

**Status:** inference-side support implemented and unit-tested; a CPU-only
capture/train/export pipeline and a trained delta now exist
(`scripts/train-remoe-router-delta.py`, measured 2026-12-20 below). No delta
ships in this tree and the runtime applies none by default: the base router
remains the only router unless `--moe-router-delta` names a file.

A router delta is an additive correction to the MoE router logits
(`ffn_gate_inp`) of each layer. ReMoE ("router fine-tuning for expert reuse")
trains that correction so tokens land on fewer, more reusable experts without
losing answer quality. The delta is a trained artifact, so the runtime can only
load, validate and apply one - it cannot invent it.

## What ships here

- `src/moe-router-delta.{h,cpp}` - the delta container, the versioned file
  format, strict model-identity binding, payload integrity, dense and low-rank
  application to router logits, and ReMoE routing (`relu` then L1 normalize).
- `src/llama-moe-router.{h,cpp}` - the context-owned holder: loads the file
  against the model, allocates the delta tensors on the buffer type of each
  layer's `ffn_gate_inp` weight and exposes them to the graph.
- The graph wiring in `llm_graph_context::build_moe_ffn`
  (`src/llama-graph.cpp`): after the router logits and before any gating or
  top-k selection, `logits += B (A x)` (or `logits += W_delta x` for a dense
  delta) as plain ggml ops. Off by default.
- The config surface: `--moe-router-delta PATH` (or `LLAMA_MOE_ROUTER_DELTA`),
  parsed with the other MoE options and carried on the context through
  `llama_context_params::moe_router_delta`.
- `tests/rdna2/test-moe-router-delta.cpp` - format roundtrip, identity and
  corruption refusals, save-time validation, application math (dense and
  low-rank agree), ReMoE normalization, the gating-direction check, the
  graph-side tensor composition (including the inert zero delta) and the
  reuse/balance gate metric.

## What does not ship here

- No delta file and no quality measurement of a production model: the trained
  example below is a bounded CPU qualification on Moon-Beam-2-8B-A1B, not a
  released artifact.
- `training/unsloth` is an Unsloth environment for other training; it has no
  router-only trainer with an anchor loss. The CPU trainer lives in
  `scripts/train-remoe-router-delta.py`.
- No small MoE test fixture in the tree: the wiring is proven at the
  tensor/math level and the live proof mode runs on a real GGUF.

## File format (`MRDXDLT1`, schema 1)

Little-endian integers, IEEE-754 binary32 floats. The file is exactly
`header + layers + trailer`; any other size is refused.

Header (176 bytes):

| bytes | field |
| --- | --- |
| 8 | magic `MRDXDLT1` |
| 4 | schema (`1`) |
| 4 | flags (bit 0: the model hash is present; other bits refused) |
| 4 | `n_layer` |
| 4 | `n_expert` |
| 4 | `n_embd` |
| 4 | reserved (`0`) |
| 64 | architecture, zero-padded ASCII |
| 64 | model GGUF SHA-256, lowercase hex, zero-padded when absent |
| 16 | reserved (`0`) |

Per layer, `n_layer` times:

| bytes | field |
| --- | --- |
| 4 | rank (`0` = dense) |
| 4 | reserved (`0`) |
| 4 x n | payload: dense `[n_expert, n_embd]`; rank `r > 0`: `A [r, n_embd]` then `B [n_expert, r]` |

Trailer (32 bytes): raw SHA-256 of every preceding byte.

A load is refused on: bad magic, unsupported schema, unknown flags or non-zero
reserved fields, zero or out-of-range shape, rank above `min(n_expert, n_embd)`,
truncation, trailing bytes, payload hash mismatch, non-finite weights,
architecture/shape mismatch against the caller, or a different model hash when
the caller provides one. An empty caller hash accepts a delta bound to any
model of the same architecture and shape; the delta's own binding is still
kept.

## Applying a delta

For a layer with input `x [n_embd, n_tokens]` and router logits
`logits [n_expert, n_tokens]`:

```
logits += scale * W_delta * x        # W_delta = A^T B^T for a low-rank delta
probs   = relu(logits)
probs  /= sum(probs)                # per token; an all-zero token stays zero
```

`scale = 0` is the identity; `scale = 1` is the trained delta. The low-rank
form costs `O(rank * (n_embd + n_expert) * n_tokens)` instead of
`O(n_expert * n_embd * n_tokens)` and is the recommended serialization.

## Training recipe (external)

1. **Collect data.** For each MoE layer, record `(hidden state after the layer
   input norm, base top-k expert ids)` over a representative corpus. The tree
   already traces selected ids (`LLAMA_MOE_CACHE_TRACE` in
   `src/llama-moe-cache.cpp`); the hidden states need a capture hook (the
   prefill embedding capture exists but was broken on the mellum graph) or a
   reference run of the same GGUF in PyTorch/Unsloth. Bind every sample to the
   GGUF SHA-256.
2. **Train only the router.** Keep the model frozen. Learn `W_delta` per layer
   (low-rank, `r` in 8..64) minimizing:
   `task loss + lambda_anchor * KL(base_probs || delta_probs) + lambda_balance * load_balance`
   where the anchor term is measured on frozen samples so routing cannot drift
   far from the base model and the balance term (e.g. Switch-style
   `n_expert * sum(f_i * p_i)`) prevents collapse onto a few experts.
3. **Serialize.** Build `moe_router_delta_model` from the GGUF facts
   (architecture, layer/expert/embedding counts, SHA-256) and call
   `moe_router_delta_save()` - or emit the format above directly. The file is
   self-hashing and bound to the exact model.
4. **Quality gate (mandatory before any default-on).** On a fixed corpus with
   matched prompt, seed, `-b` and `-ub`: KLD or perplexity of the delta model
   against the base model, a task/recall check, and the routing report
   (`moe_routing_stats_from_ids()` before/after: reuse ratio up, `load_cv` and
   `max_share` not worse past a stated bound). Reject the delta on any
   degradation; keep it opt-in otherwise.
5. **Wire and measure.** Only after the gate: apply the delta in
   `build_moe_ffn`, include "router delta present + hash" in the snapshot
   identity, and measure decode speed and quality on the three MoE presets.

The actual training is external: it needs GPU time, hidden-state export and a
trainer with an anchor loss, none of which exist in this tree.

## Honest limits

- The format, loader, application and graph composition are unit-tested on
  synthetic tensors, and the live proof mode
  (`test-moe-router-delta --live <model.gguf>`) ran a synthetic swap delta on
  Moon-Beam-2-8B-A1B on the CPU: an all-zero delta left the logits bit-identical
  and the swap delta exchanged the two experts' routing exactly at its layer.
  No trained delta exists and no quality claim is made.
- The quality gate above is a recipe, not a measurement - nothing has been
  trained or evaluated.
- The wiring applies the delta in the router weight's input basis (the
  Hadamard-folded input is reused); a router weight with per-input-channel
  input scales is not composed, which is currently excluded because
  `ffn_gate_inp` is never quantized.
- The graph-side step is always the additive logit correction; switching the
  gating itself to ReMoE (`moe_router_remoe_normalize`) is available as a
  helper but is not selected by the runtime, because changing the gating of a
  model without a measured quality gate is exactly what this item forbids.

## Trained delta: CPU recipe and measured results (2026-12-20)

Model: `D:\models\Moon-Beam-2-8B-A1B-RP-Q8_0.gguf`, SHA-256
`d9ea13ed4d5c14c42e51af9ebdea32137939503bfc3d5d22028ad6bd45cd09bb`; arch
`bailingmoe3`, 24 layers (one dense lead, 22 trunk MoE, one MTP), 128 experts,
top-8, `n_embd` 1536, sigmoid gating with a selection bias. CPU only
(`-ngl 0`, no GPU device handed to the model).

1. **Capture** (`tmp/b3-capture-router.cpp`): `ffn_norm` (the router input),
   `ffn_moe_logits`, `ffn_moe_probs` and `ffn_moe_topk` through
   `llama_context_params::cb_eval`; 486 tokens of docs text, ubatch 64. The
   capture is filtered to the exact trunk ubatch sequence because the MTP
   block reuses the last layer's name with a tiny token count. The router
   input is only capturable because `src/models/bailingmoe3.cpp` now emits the
   standard `cb(cur, "ffn_norm", il)` trace.
2. **Train** (`scripts/train-remoe-router-delta.py`): rank 8, 300 Adam steps
   per layer, loss = `anchor*KL(norm(base)||norm(gated)) + balance*n_expert*
   sum(f_i q_i) + l1*mean(sum(relu(logits')))`. Two operating points:
   conservative (anchor 10, balance 0.1, l1 0.001, lr 0.005, per-layer KL
   <= ~1e-3) and aggressive (anchor 1, balance 0.5, l1 0.01, lr 0.01, KL
   0.006..0.223).
3. **Export** (`tmp/b3-write-delta.cpp`, reusing `moe_router_delta_save`):
   MRDXDLT1 rank 8, 1,278,352 bytes; file SHA-256 `36e3f95a...` (conservative)
   and `3213a91a...` (aggressive).
4. **Validation:** `--verify` accepts the good file; a byte-flipped copy is
   refused with `router delta payload hash mismatch (corrupted file)`; both
   `llama-perplexity` and the capture load it through the runtime
   (`22 layers on CPU_Mapped, 1.12 MiB`; layers 0 and 23 are all zero and stay
   inert).
5. **Quality** (matched `-c 512 -b 128 -ub 64`, an 8 KiB eval text outside the
   capture corpus):
   - base: **PPL 20.7641 +/- 2.23691**
   - conservative delta: **20.7664 +/- 2.22976** (+0.01%, within noise)
   - aggressive delta: **21.8051 +/- 2.31233** (+5.0% - the gate rejects it)
6. **Routing** (`moe_routing_stats_from_ids`): the base router is already
   near-uniform on this corpus (load_cv 0.0159, max_share 0.0080, all 128
   experts active, entropy 6.9998 of 7 bits). With the aggressive delta the
   selected ids change at 30-63% of positions but the aggregate statistics
   stay identical to four decimals; the conservative delta leaves them
   bit-identical.

Honest limits: ReMoE has no measured headroom on this router - it is already
balanced and uses every expert, the ReMoE proxy distribution concentrates
(relu-normalized load_cv 2.6-3.8) but the runtime's sigmoid gating plus
selection bias absorbs it, and the only delta with a measurable routing effect
costs 5% perplexity. Per the quality gate in the recipe above, both deltas are
rejected for production; they are qualification artifacts of the CPU pipeline.

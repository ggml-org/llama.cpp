# Deterministic Draft Filter

A shared-library plugin that checks speculative draft tokens against a fixed set of rules -- usually a grammar compiled with XGrammar -- before they go through model verification. It removes structurally invalid drafts early, so verification slots aren't wasted on bad candidates.

The contribution is the plugin contract and integration point, not a specific validator. The reference implementation shows one example using XGrammar for grammar-constrained decoding with jump-forward support.

Any domain with a deterministic correctness rule -- legal citation formats, schema validation, regulatory constraints, structured query languages, private proprietary rules, etc. -- can implement this contract and plug it in without changing llama.cpp core.

## Background: MTP and why accept rate matters

Standard autoregressive decoding outputs one token per forward pass (1:1). Models with MTP add extra prediction heads on top of the same shared backbone, each producing one extra draft token. With 3 MTP heads, each forward pass yields 4 candidate tokens: 1 from the main head and 3 drafts from the auxiliary heads (configured via `--spec-draft-n-max 3`).

The auxiliary heads are cheap compared to the shared backbone, which is already computed. How much speedup you get depends on the accept rate -- how many draft tokens the target model accepts before rejecting. Rejected drafts cost the auxiliary head but return to single-token decoding.

On constrained hardware, that rejection is costly. On the N100 in the original benchmark (`n_max` 100), the baseline MTP accept rate was under 1% -- more than 99% of drafts were rejected. Tuning the draft budget helps a bit, but the core problem is unchanged: drafts and final tokens aren't structurally linked. The fix validates draft tokens against a language grammar before they count toward final verification, so only structurally valid drafts use verification slots.

The filter works with several drafter types: `--spec-type draft-mtp`, `draft-eagle3`, `draft-dspark`, `draft-dflash`, `draft-dflash2`, and `draft-lilicorr`. LiLiCorr support is added but lacks a test model, so its full integration coverage is not yet done.

## What this is not

The filter only checks structural correctness, not semantic correctness.

Code that parses as valid C might still be wrong semantically -- a shadowed variable, a wrong algorithm, an off-by-one. The grammar-level constraint can't check meaning. Semantic correctness is the caller's responsibility.

## Integration points

Changes to llama.cpp core are confined to:

- `include/deterministic_draft_plugin.h` -- the C SPI contract that plugin
  authors implement
- `include/llama_deterministic_draft.h` -- the consumer-facing API used by
  llama.cpp core
- `src/llama-deterministic-draft-serviceloader.cpp` -- plugin loader
  (dlopen/dlsym), feeds draft tokens to the plugin via the C API
- `common/speculative.{h,cpp}` -- sets up pipeline integration, including the filter hook in `common_speculative_draft()`, the conditional skip around `common_sampler_sample_and_accept_n`, and the stats output in `common_speculative_print_stats()`.

The plugin loader is always compiled into libllama, so the `--det-draft-*` flags work in any build.

The plugin cannot access core sampling routines. It receives tokens via the C API, returns a validation result, and core decides what to do with that result based on the flags. All domain logic lives outside core.

Only one plugin instance exists, shared across all inference slots. Each call includes an `int32_t slot_id`, and plugins store per-slot state in their own maps. Because the host serializes all calls on a single instance, plugins don't need to be thread-safe for multiple instances.

## Plugin contract

The contract is capability-based. Plugins declare their features via `deterministic_draft_get_capabilities()`, and the host gracefully reduces functionality if some capabilities are missing.

- **CAPABILITY_BITMASK** -- Before each sampling step, the plugin fills a bitmask of valid token IDs. The host calls `deterministic_draft_filter_draft()` to filter a batch of draft tokens against that bitmask: valid tokens commit to the grammar state; the process stops at the first invalid token (commit-on-accept). This is the primary validation mechanism in the reference implementation. The call also provides a `rest_action` out-parameter, so a plugin can choose to decline the round instead of truncating it (see "Declining a round" below).

- **CAPABILITY_JUMP_FORWARD** -- The plugin returns strings uniquely determined by the current grammar state, allowing deterministic sequences to be skipped without model sampling. It is part of the contract and used by the reference implementation. It is not yet wired into `common/speculative.cpp`; integrating it into the draft stream is non-trivial and deferred.

- **Rollback** -- `deterministic_draft_rollback()` undoes the last N commit calls for a given slot, ensuring grammar state stays consistent when the target model accepts fewer tokens than the plugin has committed. It is required in default mode (without intercept-all).

## Plugin architecture

```
PLUGIN AUTHOR          DISTRIBUTION           END USER
-------------          ------------           --------
plugin.cpp
#include plugin.h
implements contract
      |
      v
deterministic-        ships .so          downloads .so
draft.so         ------------------>           |
                                               v
                                     llama.cpp
                                     --det-draft-model ./plugin.so
                                           |
                                     ServiceLoader (in libllama)
                                     dlopen / dlsym
                                     deterministic_draft_filter_draft
                                     deterministic_draft_commit
                                     deterministic_draft_rollback
                                     deterministic_draft_reset
                                     deterministic_draft_destroy
                                           |
                                     common/speculative.cpp
                                     feeds draft tokens to plugin
                                     applies filter result
```

There are three parties, each with a clear role:

- Plugin author:
  - Writes a validator for their own use case.
  - Includes `deterministic_draft_plugin.h`.
  - Implements: `deterministic_draft_create`, `deterministic_draft_filter_draft`, `deterministic_draft_commit`, `deterministic_draft_rollback`, `deterministic_draft_reset`, `deterministic_draft_destroy`.
  - Compiles into a `.so`.
  - This is the only party that needs the headers.
  - Example implementations: XGrammar grammar-constrained decoding, or a private validator for a regulated organization.

- Distribution:
  - Ships the `.so` however they choose: open source on GitHub, a private artifact in a corporate repo, or something in between.
  - llama.cpp does not impose any opinion on how plugins are distributed.

- End user:
  - Gets the `.so` (downloads it or receives it).
  - Runs llama.cpp with: `--det-draft-model ./plugin.so`.
  - Never sees a header.
  - The loader (built into libllama) uses `dlopen`/`dlsym` at runtime, resolves the function pointer table, and calls into the plugin through `common/speculative.cpp`.

## Flags

| Flag | Description |
|---|---|
| `--det-draft-model <path>` | Path to the plugin (.so/.dylib/.dll). Requires a compatible `--spec-type` (see below). Does not auto-enable any `--spec-type`. |
| `--det-draft-n-max <N>` | Max tokens to validate per draft step. `-1` = all (default), `0` = disabled, `>0` = caps filter output. When positive, the value is also applied to `--spec-draft-n-max`. |
| `--det-draft-intercept-all` | Skip target verification of draft tokens; the filter is the sole verifier. Default: false. Requires `--det-draft-model`. Any compatible drafter type (see Modes below). |

The examples in `README.md` also use standard llama.cpp / speculative-decoding flags:

**Model and server**

| Flag | Meaning |
|---|---|
| `-m <path>` | Target model (GGUF). The distribution you actually sample from. |
| `-md <path>` | Separate draft/speculator model. Used by every drafter that carries its own weights: mtp (the head file), eagle3, dspark, dflash, dflash2, lilicorr. For dspark and the dflash family, `-m` is the target and `-md` is the draft. |
| `-c <N>` | Context length (KV cache size). |
| `-ngl <N>` | Layers offloaded to GPU (`99` = all). |
| `-fa on` | Flash attention. |
| `--port <N>` | HTTP listen port. |
| `--reasoning off` | Disable reasoning mode. |

Sampling (using `--temp 0`, `--top-k 1`, `--top-p 1.0` together makes it greedy and deterministic).

| Flag | Meaning |
|---|---|
| `--temp 0` | Temperature 0. |
| `--top-k 1` | Keep only the single highest-probability token. |
| `--top-p 1.0` | Nucleus at 1.0 (no truncation). |

**Speculative decoding**

| Flag | Meaning |
|---|---|
| `--spec-type <t>` | Drafter: `draft-mtp`, `draft-eagle3`, `draft-dspark`, `draft-dflash`, `draft-dflash2`, `draft-lilicorr`. |
| `--spec-draft-n-max <N>` | Max tokens per draft step. |

The plugin uses these three flags: `--det-draft-model`, `--det-draft-n-max`, and `--det-draft-intercept-all` (see the table).

**Parse errors:**

- `--det-draft-intercept-all` without `--det-draft-model`:
  `--det-draft-intercept-all requires --deterministic-draft-model (plugin not loaded)`
- `--det-draft-model` is missing a compatible `--spec-type`: `--det-draft-model` needs a drafter type (`--spec-type draft-mtp`, `draft-eagle3`, `draft-dspark`, `draft-dflash`, `draft-dflash2`, or `draft-lilicorr`).

- Intercept-all fallback: If you use `--det-draft-intercept-all` but there's no compatible drafter, the flag is removed when parsing and a warning is issued.

```
W --det-draft-intercept-all requires a compatible drafter (--spec-type draft-mtp, draft-eagle3, draft-dspark, draft-dflash, draft-dflash2, or draft-lilicorr)
```

This only happens if no compatible drafter is chosen at all; the earlier `--det-draft-model` check usually blocks that case.

| Environment Variable | Description |
|---|---|
| `DETERMINISTIC_DRAFT_GRAMMAR_DIR` | Override directory for bundled grammar files. Defaults to `<plugin_dir>/grammars/`. |

## Modes

### Default mode

The plugin filters each draft batch: `filter_draft()` commits each accepted token to the constraint state and stops at the first invalid token. The target model then verifies the surviving draft tokens using standard rejection sampling. If there's disagreement -- target rejects a token the filter accepted -- the plugin state rolls back to the accepted prefix so the constraint stays consistent with what was actually emitted. The final token of each step (the correction or bonus) is committed to the same plugin, so the grammar state never desyncs from the emitted output.

Available for all six compatible drafter types: MTP, Eagle3, DSpark, DFlash, DFlash2, and LiLiCorr (no test model yet).

### Intercept-all mode

- When using intercept-all, no target verification of draft tokens occurs.
- The filter is the only checker: any token the filter accepts becomes output.
- The target forward still runs every round; intercept-all removes the verification comparison (the rejection-sampling check), not the forward pass.
- This flag is available for all six compatible drafter types: MTP, Eagle3, DSpark, DFlash, DFlash2, and LiLiCorr (no test model yet).
- intercept-all keeps the full prefix that survives the filter, so the emitted stream follows the filter-constrained draft distribution, not the target's.
  - This is the trade-off: the filter ensures structure, not semantics, so it's only suitable where that structural guarantee is what you need.
- The filter runs on the same tokens in both intercept-all and default mode -- the draft head and bonus token both pass through it.
- The difference is whether the target model gets a veto over the draft head:

| mode | draft head | bonus | target verifies draft head? |
|---|---|---|---|
| default | filtered | target-sampled, committed to filter | **yes** |
| intercept-all | filtered | filtered | **no** (filter is sole verifier) |

Intercept-all emits every token that passes the filter (nothing is rejected), while default mode still lets the target reject those tokens. The filter runs before the target batch is built, so tokens marked invalid by the filter never reach the target in either mode.

The speedup from skipping target verification is biggest when draft acceptance is normally low, and the target forward (which fills the target KV cache and feeds drafters that use target layer outputs) still runs each round.

## How the filter integrates

Drafts go through `llama_deterministic_draft_filter_draft()` inside
`common_speculative_draft()` before verification. It:
- commits each accepted token to the plugin constraint state as a side effect,
- stops at the first token that fails the filter.

If the filter rejects any token, the draft is cut back to the valid prefix.
If the plugin declines the round, the draft stays unchanged and the round
falls through to normal speculative decoding;
`common_speculative_print_stats()` reports these rounds as `#skipped`.

The final token -- bonus in intercept-all mode, correction/bonus in default mode -- is
committed to the same plugin in `common_speculative_sample_and_accept()`.
- In intercept-all: it also passes through the filter before being emitted.
- In default mode: it's the target's own unconstrained sample; it is committed
  only to keep the plugin state aligned with what was emitted.

In default mode, after the target verification loop, the plugin state is rolled
back to the prefix the target actually accepted, using
`deterministic_draft_rollback()`, so the plugin constraints match the emitted
tokens.

## Declining a round

Different content needs different rules. For example, forcing a Java grammar on prose answers doesn't just make the help worse: it breaks it. The `filter_draft()` call turns drafts into empty strings, and the bonus token is forced to be valid under that grammar, so the model is pushed to speak Java-like text. It can only say anything else at the end-of-generation (EOG).

To control this, `deterministic_draft_filter_draft()` provides an `int32_t * rest_action` pointer. The host sets it initially to `DETERMINISTIC_DRAFT_REST_ENFORCE`. A plugin that wants to skip the rule for a round changes it to `DETERMINISTIC_DRAFT_REST_SKIP`. In that round, the host ignores the returned prefix, keeps the full draft, and lets the target model verify it normally. The bonus token is unconstrained, so output and speed are the same as normal speculative decoding.

The plugin decides when to do this. The reference plugin tracks its own match rate over a rolling window. It starts by never enforcing (skip every round). Once the rule is correct on most tokens in a window, it turns enforcement on. When the match rate falls too low, it turns it off again. You can fine-tune this behavior with two environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `DET_DRAFT_REGEX_WINDOW` | `256` | Draft tokens per window. `0` disables the check (always enforce). |
| `DET_DRAFT_REGEX_MIN_MATCH` | `0.5` | Fraction of a window that must be rule-valid to enforce. |

- The window is the plugin's own signal and acts as a proxy: a bad drafter can collapse the rate, and output that is syntactically correct but semantically wrong can keep it high.
- `rest_action` may be NULL. The host also uses this entry point to test a single candidate token; if it is NULL, that means "test, not a full round": don't set an action, and don't count this call toward the window.
- Declining is not the same as truncating. Truncating means "the draft ends here"; declining means "this rule has nothing to say about this round".

## Relationship to MTP

MTP uses the existing framework without changes. The filter integrates with it instead of replacing or forking it. Using `--det-draft-model` does not automatically enable `--spec-type draft-mtp`; you must specify a compatible `--spec-type` yourself. If the model has no MTP auxiliary heads (i.e., `n_layer_nextn == 0`), llama.cpp refuses to start with the usual MTP error.

## Tests

`tests/test-deterministic-draft.cpp` registers 20 tests that cover:
- loading plugins
- capability negotiation
- error handling
- filter/commit/rollback semantics
- a bitmask constraint
- declining a round (`test_regex_plugin_skip_fallback`)
- whitespace/EOG handling in the reference plugin (`test_regex_plugin_filter_whitespace_eog`)
- intercept-all support across all compatible drafter types (`test_intercept_all_compatible_drafters`)

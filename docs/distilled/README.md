# Distilled Model Plugins

Distilled plugins are dynamically loaded shared libraries (`libllama-distilled-*.{so,dylib}` / `llama-distilled-*.dll`) that provide model- and hardware-specialized execution engines behind the standard `llama.cpp` C API.

By default (`LLAMA_DISTILLED=1` / `auto`), `libllama` probes available distilled plugins on the plugin search path during model and context initialization. If a plugin matches both the model signature and context execution signature, inference routes to the plugin transparently; otherwise `libllama` falls back to standard `ggml` execution.

## Distillation Process

Distillation turns a general-purpose `ggml` graph into a lean, hardware-specialized plugin for a target model family, while feeding generalizable wins back into mainline `llama.cpp`.

```mermaid
flowchart TD
    A["1. Baseline & Target Pinning (model + quant + hardware; parity & perf baseline)"]
    B["2. Standalone Bring-Up (scaffold from src/distilled/stub; single-dispatch step; parity gate)"]
    C["3. Native Layouts & Glue Elimination (hardware-native weights/KV/state; optional distilled.layout repack)"]
    D["4. Stage Fusion & On-Chip Residency (fuse norm/proj/act/residual in on-chip mem/TCM/regs; split decode vs prefill)"]
    E["5. Profile, Audit & Verify (greedy parity, perplexity, RAM budget, stage profiling & tracing vs main backend)"]
    F["6. Backport to Mainline (record generalizable wins & negative results in *-backport-ideas.md)"]

    A --> B --> C --> D --> E
    E -->|Next bottleneck| D
    E -->|Generalizable wins| F
```

1. **Baseline & Target Pinning**: Fix the target model, quantization, and hardware. Capture baseline greedy outputs, `llama-bench` (`pp`/`tg`), long-context timings, memory footprint, and profiler breakdowns with `LLAMA_DISTILLED=0`.
2. **Standalone Bring-Up**: Start from `src/distilled/stub/`, specialize to fixed model/hardware shapes, collapse per-op host dispatch into a single step call, and verify exact greedy parity against the main `ggml` backend.
3. **Native Layouts & Glue Elimination**: Adopt hardware-native weight, KV cache, and recurrent state layouts (with optional offline `repack_model` + `distilled.layout` for zero-copy load) to eliminate transpose, concat, and copy glue ops.
4. **Stage Fusion & On-Chip Residency**: Fuse norm -> projection -> activation -> residual chains keeping intermediates in fast on-chip memory (TCM, shared/threadgroup memory, and registers), separate decode from prefill execution paths, and fuse single-context MTP drafting where supported.
5. **Profiling, Tracing & Verification Gate**: Every distilled plugin MUST implement the original backend's built-in host-facing stage profiling and tracing contract (per-stage wall-clock/cycles, hardware counters, and worker/timeline traces exported via `LLAMA_DISTILLED_PROFILE` and the original backend's profiling env vars). Do NOT strip tracing instrumentation or substitute ad-hoc device-log-only prints for the standard host profiling interface. Each optimization step must pass greedy parity, perplexity checks, memory budgets, and backend-specific kernel audits before advancing.
6. **Mainline Backport Loop**: Document generalizable wins and negative results in `docs/distilled/<backend>/<model>-backport-ideas.md` so proven optimizations flow back into mainline `ggml` backends and `llama.cpp`.

## Why Distill? (Collapsed Layers & Custom GGUF Loaders)

In the standard `llama.cpp` path, every decode step traverses multiple general-purpose abstraction layers:

```text
llama_context -> model graph builder (src/models/*) -> ggml_backend_sched -> per-op buffer/graph dispatch -> generic ggml backend kernels
```

A distilled plugin collapses these intermediate layers into a single direct step call (`decode`) with compile-time model shapes, pre-allocated static arenas, and fused multi-op kernels that keep intermediates in on-chip memory (TCM, shared memory, and registers).

Each plugin also implements its own GGUF loader rather than reusing `llama_model_loader`'s per-tensor `ggml` allocations:

- **Hardware-native weight layouts**: Repacks weights into tiled, blocked, or Structure-of-Arrays (SoA) layouts suited to the target accelerator (at load time or offline via `repack_model` + `distilled.layout`).
- **Coalesced allocation & one-shot transfers**: Packs related weights contiguously into bounded memory slabs/arenas (for example, grouping per-layer norms, biases, or `QKV` / `gate+up` weights together) so the hardware can DMA or prefetch multiple tensors in a single transfer while minimizing device memory mappings.
- **Custom residency & streaming policies**: Enables model-specific memory placement such as zero-copy `mmap` of pre-repacked arenas, bounded expert caches for MoE models, or keeping large sparse tables in host `mmap` instead of pinning them on the accelerator.

## Runtime Architecture & Routing

```mermaid
flowchart LR
    M["llama_model_load_from_file"] --> MS["Build model_spec + probe_model (+ optional AUTO_REPACK)"]
    MS --> C["llama_init_from_model"]
    C --> ES["Build exec_spec + probe_context"]
    ES -->|Matched| D["Distilled Plugin (with per-step runtime guard)"]
    ES -->|Not matched / unsupported| F["Lazy Fallback to Standard ggml"]
```

1. **Discovery**: `src/llama-distilled.cpp` scans `LLAMA_DISTILLED_PATH` (colon-separated on POSIX, semicolon-separated on Windows), or by default the `libllama` directory and executable directory.
2. **Spec Matching**:
   - At `llama_model_load_from_file`, `libllama` builds a `model_spec` string describing architecture, layer/head/FFN dimensions, GDN/MoE/HC/indexer/PLE/MTP structure, weight dtypes (`w=...`), and optional `distilled.layout` metadata.
   - At `llama_init_from_model`, `libllama` builds an `exec_spec` string describing context type, causal flag, KV dtypes, `n_ctx`, `n_seq_max`, RoPE params, and active runtime features (`embd`, `einp`, `mnd`, `lora`, `cvec`, `smpl`, `rss`, `trn`).
   - Each plugin variant advertises a declarative `spec` string using `=`, `<=`, `>=`, and `|` alternatives. The highest-scoring matching variant is selected.
   - If a context requests unsupported features (e.g. `embeddings=true` or `offload_kqv=false`), `libllama` reloads standard `ggml` tensors lazily and falls back cleanly.
3. **Runtime Guard**: `llama_context::decode()` verifies that mutable runtime flags (embeddings, causal mask, LoRA, control vectors, M-RoPE, device samplers) still match the active variant's spec before dispatching ubatches.
4. **Offline Repacking**: Plugins that benefit from a pre-repacked weight layout can implement the optional `repack_model` callback and tag output GGUFs with `distilled.layout`. Users can run `llama-distilled-repack` offline or set `LLAMA_DISTILLED_AUTO_REPACK=1` (sidecar) or `replace`.
5. **Fused MTP Speculative Decoding**: Plugins that support multi-token prediction can implement `has_mtp`, `mtp_draft`, and `mtp_accept`, which `common/speculative.cpp` uses automatically in single-context mode.

## Environment Variables

- `LLAMA_DISTILLED`: `1`/`auto` (default, enable auto-routing), `0`/`off` (disable distilled plugins), or a regex matched against plugin `spec` strings (e.g. `LLAMA_DISTILLED="id=stub-qwen35-tight"`).
- `LLAMA_DISTILLED_PATH`: Override plugin search path (directories or explicit shared library files).
- `LLAMA_DISTILLED_AUTO_REPACK`: `1` to auto-repack to a `<stem>-repacked-<layout>.gguf` sidecar on first load (e.g. `-repacked-htp-v1.gguf`, `-repacked-metal-v1.gguf`), `replace` to repack in place, `0` (default) to disable.
- `LLAMA_DISTILLED_PROFILE`: Enable host-facing stage profiling (`0` off, `1` per-stage timings, `2` hardware counters / extended summary, `3` timeline trace where supported). Plugins also honor the original backend's native profiling env var where applicable.

## Plugin Naming Conventions & Stub Reference

Each plugin lives under `src/distilled/<model>/<backend>/` and is self-contained (sharing `src/llama-distilled.h` and optionally reusing build tools/utility headers from the corresponding mainline backend, while keeping all model kernels inside the plugin):

- CMake target: `llama-distilled-<short-model>-<backend>`
- Host files: `plugin.{cpp,mm}`, `engine.{h,cpp,mm}`, `loader.{h,cpp,mm}`, plus backend-specific files in kebab-case
- Build helpers: kebab-case
- Log prefixes: `<short-model>-<backend>:`
- GGUF metadata keys: `distilled.layout` (required for pre-repacked GGUFs so standard `ggml` refuses to mis-load them), plus plugin-specific `distilled.*` keys
- User docs & backport notes: `docs/distilled/<backend>/<model>.md` and `docs/distilled/<backend>/<model>-backport-ideas.md`

For a complete, compiling reference plugin implementing the full `llama_distilled_iface` ABI (multi-variant discovery, `probe_*`, `model_*`, `context_*`, `decode`, memory/state callbacks, fused MTP, and `repack_model`), see `src/distilled/stub/` (`plugin.cpp` and `CMakeLists.txt`) and its end-to-end test suite in `tests/test-distilled.cpp`.

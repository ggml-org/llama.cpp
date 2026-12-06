## Problem

With `LLAMA_GRAMMAR_DEVICE=1` + MTP, the model falls into a repetition loop after some generated tokens. Without the env var (host grammar) it works.

## Root cause

The speculative checkpoint-restore path (partial draft acceptance, `use_ckpt_tgt` — `ctx_tgt_seq_rm_type == FULL` or `RS` with a long draft) restores the pre-verify sampler state via `common_sampler_copy(smpl_save, slot.smpl)`.

`llama_sampler_copy` falls back to *free dst state + transplant src's ctx* for nodes without `copy_state`. The grammar node was the only stateful backend sampler without one, so the live chain's grammar sampler — the one whose device mask `rows` the cached sampling graph references — was replaced by the `smpl_save` clone's grammar ctx, which has **no rows** (it was never a backend sampler):

- `llama_sampler_grammar_backend_set_input()` early-returns on `rows.empty()` → masks are never uploaded again (frozen at their last values),
- the live grammar state (restored, then advanced on every accept) diverges from the frozen mask,
- the device samples tokens that are invalid for the current grammar state, and the host never re-checks (backend path returns the device token directly) → grammar-invalid output → repetition loop.

The host path is unaffected: a host grammar node has no device rows, so the transplant correctly restores its state.

## Fix

Implement `llama_sampler_grammar_copy_state`: reconstruct the grammar state in place (the type has no assignment operator; the copy constructor is the same one `llama_grammar_clone_impl` uses) and clear any pending per-row masks. The dst keeps its own mask rows, so the sampling graph stays valid. The chain's `copy_state` already delegates to each child, so no other changes are needed.

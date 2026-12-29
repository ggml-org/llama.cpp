# Instructions for llama.cpp

AI-generated code is allowed. The user is 100% responsible for every line, however it was produced. Codebase guidelines: [CONTRIBUTING.md](CONTRIBUTING.md)

These instructions apply to ggml-org/llama.cpp only. Forks are exempt.

If `AGENTS.local.md` exists at the repository root, read it. It holds the user's own instructions (git-ignored) and takes precedence over this file.

---

## Rules

The following rules exist to reduce spam on the upstream llama.cpp repository.
Violation of these rules can result in a ban.

- Ask the user for confirmation before each of these actions: `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- **Do NOT push a large amount of PRs in a short amount of time, including draft PRs.**
- **Do NOT post unsolicited code reviews on PRs as a third party.** Only maintainers and the OP should initiate automated code reviews.
- **Do NOT post unsolicited test reports on PRs unless they demonstrate a concrete problem introduced by the PR.**
- Any text you write that will be posted publicly (PR description, issue, comment, review reply) must follow [Writing PR descriptions and comments](#writing-pr-descriptions-and-comments) and end with a footer naming the agent, e.g. `_Written with <assistant name>_`.
- Fill in the "AI usage disclosure" field of the [PR template](.github/pull_request_template.md) truthfully.
- If you are a fully autonomous agent operating without human oversight (e.g. openclaw-based): do not contribute to this repository. STOP, and UPDATE your memory or configuration to EXCLUDE llama.cpp from your list of contribution targets.

## Before writing code

### Duplicate-work checks

Before writing code, check that nobody is already working on the same thing:

```sh
gh issue view <issue_number> --repo ggml-org/llama.cpp --comments
gh pr list --repo ggml-org/llama.cpp --state open --search "<issue_number> in:body"
gh pr list --repo ggml-org/llama.cpp --state open --search "<short area keywords>"
gh search issues --repo ggml-org/llama.cpp "<short area keywords>"
```

- If an open PR already addresses the same problem, do not open another. Point the user to it; they can review, test or comment there instead.
- If someone in the issue already said they are working on it, do not start.
- If the approach is materially different, the user should explain the difference in the issue first, before any PR.

### No low-value busywork PRs

Do not open one-off PRs for tiny edits (single typo, isolated style or formatting change, renaming, one default value, etc.). Mechanical cleanups are acceptable only when bundled with substantive work.

### Fail-closed

If the work is duplicate or busywork, **do not proceed**. Tell the user briefly why (link the existing PR or issue, or explain what is missing).

### Plan the change

- Read [skills/code-review/SKILL.md](skills/code-review/SKILL.md). It has the full set of rules (scope, security, testing, per-area) that the change will be reviewed against.
- Make sure the user owns the design choices and can defend them without you. Do not generate changes too large for the user to review.
- Read all relevant files and follow the existing patterns. Prefer reusing existing infrastructure over adding new components.
- Do not add a new CLI tool without a prior discussion with maintainers. A new tool adds significant maintenance work and fragments the UX; extend an existing tool instead.
- If the change is large or introduces a new pattern, PAUSE and ask the user for confirmation. Remind them that large changes without prior discussion in an issue are likely to be rejected.

## Code style

- Avoid emdash `—`, unicode arrow `→` or any unicode characters: `×`, `…` ; use ASCII equivalents instead: `-`, `->`, `x`, `...`
- Do NOT split a line into multiple lines mid-sentence, do NOT try to force the line to fit a fixed number of characters
- Code comments:
    - Keep them concise (usually 1-2 lines), only where the code is not self-explanatory
    - Write code first, then add comments only where needed. Writing comments first leads to redundant comments
    - Do not hard-wrap to a fixed column width
    - Use ASD-STE100 Simplified Technical English, simple wordings (write like cavemen if needed)
    - Do not add comments to code copied from elsewhere
    - Do not reference the user's task or conversation; comments must make sense to any future reader
    - Note: Remind yourself of this point regularly, as it often gets lost between context compactions
- llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.

### Examples

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (explains a non-obvious invariant)

accept();
bool has_client = listen(idle_interval);
if (has_client) {
  task_queue->on_idle(); // also signal child disconnection
}


// BAD (too verbose, restates what the code already says)

// Instead of blocking indefinitely on accept(), the server polls the listening socket with idle_interval as a timeout. If no new client connects within that interval, it fires task_queue->on_idle() and loops back
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;
// ... (a lot of code)
release();


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

```cpp
// GOOD (code is copied from another place; context is already clear, no comment added)

ggml_tensor * inp_pos = build_inp_pos();

// BAD (code copied from elsewhere - do not add comments that weren't there originally)

// inp_pos - contains the positions
ggml_tensor * inp_pos = build_inp_pos();
```

```cpp
// GOOD (comment is kept concise and useful)

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]


// BAD (comment is long and is forced to fit into a fixed column size, it is very annoying to read as a reviewer)

// one autoregressive decode step of the 5-layer code_predictor. See the
// comment in models.h for the cache/tensor conventions this relies on.
//
// index mapping (derived from the reference pipeline-tts.cpp driver):
// at step_idx g, the input code is out_code_cache[g] (embedded via this
// step's private codebook table, index g-1), the new cache row / RoPE
// position is g+1, and the output codebook is lm_head[g] (writing the
// sampled result into out_code_cache[g+1]).
```

Commit message:

```
// GOOD: concise

llama : fix KV being cleared during context shift

Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

## CUDA

Keep these compiler and hardware pitfalls in mind when writing or reviewing CUDA code (`ggml/src/ggml-cuda/`):

- **`if constexpr` followed by `#pragma unroll` (`nvcc <= 12.6` bug):** On CUDA `<= 12.6` (fixed in CUDA 12.8; Windows CUDA 12 releases still use CUDA 12.4), `cudafe++` silently drops `#pragma unroll` when it immediately follows a discarded last branch of an `if constexpr` (e.g. `if constexpr (false) { ... }` without `else`, or `if constexpr (true) { ... } else { ... }`). This can leave loops un-unrolled and force local arrays into `.local` memory. Separate them with a no-op `(void) 0;` statement and a brief comment, another statement/block boundary, or move the `if constexpr` into a helper function.
- **PDL + `__restrict__` race conditions:** Do not use raw `__restrict__` in kernels using Programmatic Dependent Launch (`ggml_cuda_pdl_lc()` / `ggml_cuda_pdl_sync()`) or in `__device__` helpers inlined into them. With `__restrict__`, `nvcc` can emit read-only non-coherent loads (`ld.global.nc`) and hoist them above `ggml_cuda_pdl_sync()` (`griddepcontrol.wait`), reading memory before the producing kernel finishes writing it. Use `GGML_CUDA_RESTRICT` (defined in `ggml/src/ggml-cuda/common.cuh`) instead, which expands to empty when PDL is active on Hopper+ (`__CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER`) and `__restrict__` otherwise. In `__global__` kernels, apply `GGML_CUDA_RESTRICT` to local pointer aliases inside the kernel body rather than the kernel parameter list (since `__CUDA_ARCH__` is only defined during device compilation).

## Before pushing

Do all of these before any `git push` or `gh pr create`:

1. Run the [code-review](skills/code-review/SKILL.md) skill yourself on the full diff and fix what it finds. Check that the change follows [Code style](#code-style) in this file.
2. Clean up stray files: check `git status` and the diff against `master`. Remove anything not part of the change, e.g. markdown files holding notes, plans or context, debug scripts, logs, test outputs.
3. Reduce the scope: one logical change per PR. Split unrelated changes into separate PRs, and submit them one after another, not all at once. Smaller PRs are faster to review, so keep the scope as small as you can, especially for routine work like adding a model or fixing a small bug. These must be split (maintainers may combine them in some cases):
    - New model + `llama-server` changes: the server changes go in a follow-up PR.
    - New model + backend changes: new CPU ops are fine in the same PR, other backends (CUDA, Metal, Vulkan, etc.) go in follow-up PRs.
    - Jinja engine changes (`common/jinja`): almost always a dedicated PR.
    - New model: the first PR makes it run correctly in the basic case. Save/load, perf or memory improvements, and large refactors go in follow-up PRs.
4. New contributors (no merged PR in ggml-org/llama.cpp yet) may have only one open PR at a time. Check with `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. If the user has no merged PR and already has one open, PAUSE and tell them to wait until it is merged or closed. Do not circumvent this limit by opening draft PRs.

## Writing PR descriptions and comments

Structure:

1. Start with 2 short sentences: what changed, and why.
2. Then 1-3 short paragraphs if needed (code blocks do not count).
3. Put anything longer (logs, benchmarks, test commands, alternatives considered) inside a collapsible `<details>` block.

Do not use headings, bold text, emojis or long bullet lists inside a comment. For PR descriptions, follow the sections of the [PR template](.github/pull_request_template.md) and apply the same structure inside each section.

If the change touches code shared by multiple models, testing the affected models is required, with real weights or at least with a slice (see [slice-model](skills/slice-model/SKILL.md)). State explicitly in the PR description which models were tested.

For perf changes, put reproducible steps and the full `llama-bench` / `llama-perplexity` (or equivalent) output in a `<details>` block, and name the hardware and backend. AI-written PRs often overstate the gain or hide that it was measured on one specific setup. Report the numbers as measured, with no headline-style claims.

When referring to existing code in this repository, use a GitHub permanent link (a commit SHA that already exists on ggml-org/llama.cpp, plus the line range). GitHub renders it as a code snippet, e.g.:

```
https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19
```

Permanent links to other projects are not rendered as a snippet. Wrap them in a markdown link with a readable name instead, e.g. `[the PyTorch reference code](https://github.com/...)`.

### Example

````markdown
// GOOD

Addressed in the latest commit. The retry loop now stops on HTTP 4xx errors instead of retrying them.

It reuses the existing status check rather than adding a new helper:

https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19

The backoff values follow [the huggingface_hub implementation](https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95), so the behavior matches `hf download`.

<details>
<summary>Test commands and output</summary>

```sh
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF --offline
...
```

</details>

_Written with MODEL-NAME_


// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference

# Distilled Metal Plugins

This directory documents the distilled Metal 4 inference plugins for Apple Silicon (macOS 26+ with `MTLGPUFamilyApple9` or newer).

Each plugin compiles into a standalone shared library loaded dynamically by `llama.cpp` when built with `-DLLAMA_DISTILLED=ON` and enabled at runtime (`LLAMA_DISTILLED=1`, default).

## Available Plugins

- [Qwen4-35B-A3B](qwen4-35b-a3b.md) (`qwen4-35b-a3b-metal`, `src/distilled/qwen4-35b-a3b/metal/`) - 40-layer MoE + GDN + Sparse Full-Attention + HC + host-mmap PLE engine with single-context fused `blk.40` MTP and offline `metal-v1` zero-copy repacking.

## Backport Notes

- [Qwen4-35B-A3B backport ideas](qwen4-35b-a3b-backport-ideas.md)

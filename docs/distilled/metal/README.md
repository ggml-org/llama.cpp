# Distilled Metal Plugins

This directory documents the distilled Metal 4 inference plugins for Apple Silicon (macOS 26+ with `MTLGPUFamilyApple9` or newer).

Each plugin compiles into a standalone shared library loaded dynamically by `llama.cpp` when built with `-DLLAMA_DISTILLED=ON` and enabled at runtime (`LLAMA_DISTILLED=1`, default).

## Available Plugins

- [Qwen3.5-4B](qwen3.5-4b.md) (`qwen35-4b-metal`, `src/distilled/qwen3.5-4b/metal/`) - 32-layer dense hybrid GDN + Full-Attention engine with native `F16` and planar `Q8_0` KV cache support.

## Backport Notes

- [Qwen3.5-4B backport ideas](qwen3.5-4b-backport-ideas.md)

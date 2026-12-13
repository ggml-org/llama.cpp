# Qwen3.5-4B Distilled Metal Plugin

This plugin provides a fused Metal 4 engine for `Qwen3.5-4B` (`arch=qwen35`) on Apple Silicon (macOS 26+, `MTLGPUFamilyApple9` and `MTLGPUFamilyMetal4`). It runs all 32 layers (24 Gated DeltaNet + 8 Full-Attention with partial NeoX RoPE `rot=64` and fused sigmoid gate) directly on the GPU using 16-byte-aligned SoA weight layouts and Metal 4 `mpp::tensor_ops::matmul2d` prefill kernels.

## Supported Quantization and KV Cache Types

- Weights: `Q4_0` (linear projections, `ffn_gate`/`ffn_up`), `Q4_0` or `Q4_1` (`ffn_down`), `Q8_0` (`ssm_alpha`/`ssm_beta`/`ssm_out`), `Q6_K` (`token_embd` / `output`), `F32` (norms and `ssm_conv1d`/`ssm_a`/`ssm_dt.bias`).
- KV cache: native `F16` (`-ctk f16 -ctv f16`, default) and planar split-scale `Q8_0` (`-ctk q8_0 -ctv q8_0`, 272 B/head/pos).
- Context: up to `131072` tokens, up to `16` parallel sequences.

## Build

```sh
cmake -B build -DLLAMA_DISTILLED=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build -j
```

## CLI Example (`llama-cli`)

Run with native `F16` KV cache (default) or add `-ctk q8_0 -ctv q8_0` for planar `Q8_0` KV cache. Set `LLAMA_DISTILLED=0` to compare against stock `ggml-metal`:

```sh
LLAMA_DISTILLED=1 ./build/bin/llama-cli \
  -m Qwen3.5-4B-Q4_0.gguf \
  -ngl 99 -c 32768 -ub 1024 -fa on \
  --temp 0 --seed 42 -n 256 --single-turn \
  -p "Explain how Apple Silicon unified memory works:"
```

## Useful Environment Variables

- `LLAMA_DISTILLED=1|0`: Enable or disable the distilled plugin (enabled by default when built with `-DLLAMA_DISTILLED=ON`).
- `LLAMA_DISTILLED_PROFILE=1`: Print per-stage GPU timing summary on exit.
- `GGML_METAL_CAPTURE_COMPUTE=<N>`: Capture the N-th ubatch to `/tmp/perf-metal-<pid>.gputrace` for Xcode Metal Debugger (requires `METAL_CAPTURE_ENABLED=1`).

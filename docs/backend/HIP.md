# llama.cpp for HIP (AMD ROCm)

- [Background](#background)
- [Supported Hardware](#supported-hardware)
- [Build](#build)
  - [Linux](#linux)
  - [Windows](#windows)
- [MoE Models on Limited VRAM](#moe-models-on-limited-vram)
- [Troubleshooting](#troubleshooting)
  - [HSA_OVERRIDE_GFX_VERSION breaks multi-GPU systems](#hsa_override_gfx_version-breaks-multi-gpu-systems)
  - [Q8_0 garbled output on HIP](#q8_0-garbled-output-on-hip)
  - [Flash Attention partial support on RDNA3](#flash-attention-partial-support-on-rdna3)
  - [ROCm device library not found](#rocm-device-library-not-found)
  - [HSA_ENABLE_SDMA](#hsa_enable_sdma)
- [Performance Tips](#performance-tips)

## Background

The HIP backend enables GPU acceleration on AMD GPUs via [ROCm](https://rocm.docs.amd.com/). HIP (Heterogeneous-compute Interface for Portability) is AMD's GPU programming API, similar to CUDA.

### Supported generations

| Architecture | GPU Family | Example GPUs | ROCm Support |
|:---:|:---:|:---:|:---:|
| RDNA3 | gfx1100 | RX 7900 XTX/XT/GRE | Native (ROCm ≥5.5) |
| RDNA3 | gfx1101 | RX 7800 XT, 7700 XT | Native (ROCm ≥5.5) |
| RDNA3 | gfx1102 | RX 7600 XT/7600 | Native (ROCm ≥6.0) |
| RDNA3.5 | gfx1150 | Radeon 890M/880M | Native (ROCm ≥6.3) |
| RDNA3.5 | gfx1151 | Strix Halo iGPU | Native (ROCm ≥6.3) |
| RDNA3.5 | gfx1152 | Radeon 860M/840M | Native (ROCm ≥6.3) |
| CDNA2 | gfx90a | MI210, MI250X | Native |
| CDNA3 | gfx942 | MI300X | Native |
| RDNA2 | gfx1030 | RX 6900 XT, 6800 XT | Native |

For GPUs not listed above, check the [LLVM AMDGPU target list](https://llvm.org/docs/AMDGPUUsage.html#processors).

## Build

### Linux

Make sure ROCm is installed. You can install it from your distro's package manager or from: [ROCm Quick Start (Linux)](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/tutorial/quick-start.html#rocm-install-quick).

```bash
# Find your GPU target
rocminfo | grep gfx

# Build (replace gfx1102 with your target)
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1102 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)
```

If you see `cannot find ROCm device library`, see the [troubleshooting section](#rocm-device-library-not-found).

### Windows

Using x64 Native Tools Command Prompt for VS:

```batch
set PATH=%HIP_PATH%\bin;%PATH%
cmake -S . -B build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

## MoE Models on Limited VRAM

Mixture-of-Expert models (e.g., Qwen3/4, DeepSeek, Mixtral) have large expert FFN layers that may not fit in VRAM. The `-cmoe` flag keeps expert weights on the CPU while offloading all attention and normalization layers to the GPU:

```bash
llama-server \
  --model model.gguf \
  -ngl 99 \
  -cmoe \
  --moe-cache-mib 4096 \
  --moe-cache-cpu-share 0.5 \
  -c 32768 \
  --cache-type-k q4_0 --cache-type-v q4_0
```

| Flag | Purpose |
|---|---|
| `-ngl 99` | Offload all layers to GPU (attention, norms, embeddings) |
| `-cmoe` | Keep expert FFN weights on CPU |
| `--moe-cache-mib N` | GPU cache (MiB) for frequently-used experts |
| `--moe-cache-cpu-share F` | Fraction of cache misses computed on CPU (0.0–1.0) |
| `--cache-type-k q4_0` | Quantize KV cache keys to q4_0 (saves ~75% KV memory) |
| `--cache-type-v q4_0` | Quantize KV cache values to q4_0 |

**Example**: Qwen4-35B-A3B Q8_0 (59 GB, 256 experts, 8 active/token) on a 16 GB GPU:
- Without `-cmoe`: only 5–14 of 40 layers fit on GPU
- With `-cmoe`: all 40 layers on GPU at ~57% VRAM, experts streamed from CPU via AVX-512/AVX2

For more details, see [MoE Cache documentation](/docs/moe-cache.md).

## Troubleshooting

### HSA_OVERRIDE_GFX_VERSION breaks multi-GPU systems

**Symptom**: `HSA_STATUS_ERROR_OUT_OF_RESOURCES` or "no ROCm-capable device detected" despite having a supported GPU.

**Root cause**: Setting `HSA_OVERRIDE_GFX_VERSION` (e.g., `11.0.0` or `11.0.2`) globally affects *all* HSA agents, including integrated GPUs. On systems with both a discrete GPU (e.g., gfx1102) and an iGPU (e.g., gfx1036 Raphael), the HSA runtime rejects the cross-generation override on the iGPU, causing initialization to fail entirely.

**Fix**: Remove `HSA_OVERRIDE_GFX_VERSION` from your environment. ROCm ≥6.0 natively supports most consumer RDNA3 GPUs without overrides.

Check these locations:
```bash
# Shell configs
grep -r "HSA_OVERRIDE" ~/.bashrc ~/.zshrc ~/.config/fish/config.fish

# Fish universal variables
fish -c "set -S HSA_OVERRIDE_GFX_VERSION"

# Systemd user environment
systemctl --user show-environment | grep HSA_OVERRIDE

# System-wide
grep -r "HSA_OVERRIDE" /etc/environment /etc/profile.d/
```

Remove any matches found. For systemd services, restart the user manager or log out and back in.

> **Note**: The override was commonly needed for ROCm <6.0 to run on GPUs not yet in the official support matrix. With ROCm ≥6.0, it is no longer necessary for most consumer GPUs and actively breaks multi-GPU systems.

### Q8_0 garbled output on HIP

**Symptom**: Model produces garbled text (e.g., floods of `///////////////` or random characters) with Q8_0 quantized models on AMD GPUs.

**Root cause**: HIP compiles `char` as unsigned by default (unlike CUDA where `char` is signed). The Q8_0 dequantization kernels used `char2`/`char4` types that became unsigned on HIP, corrupting the signed weight values.

**Fix**: This was fixed in [PR #33585](https://github.com/ggml-org/llama.cpp/pull/33585) (merged 2025-06-11). Ensure your build includes this commit or is from a later date. If using a third-party distribution (e.g., Ollama), verify it includes this fix.

This affects Q8_0 quantization specifically. Other quantization types (Q4_K_M, Q6_K, etc.) may work correctly on older builds.

### Flash Attention partial support on RDNA3

**Symptom**: Log messages like `Flash Attention over K/V rows not supported`.

**Explanation**: Flash Attention is partially supported on RDNA3 GPUs (gfx1100–gfx1102). The fused FA kernel works for some configurations but falls back to the non-fused path for others. This is expected behavior and has minimal performance impact for typical context lengths (≤32k).

No action needed. The fallback is automatic and correct.

### ROCm device library not found

**Symptom**: `clang: error: cannot find ROCm device library`

**Fix**: Locate the device library directory and pass it explicitly:

```bash
find /opt/rocm -name "oclc_isa_version_*.bc" -print -quit 2>/dev/null

# Then build with:
HIP_DEVICE_LIB_PATH=/path/to/found/directory \
  cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1102 -DCMAKE_BUILD_TYPE=Release
```

### HSA_ENABLE_SDMA

On some RDNA GPUs, the System DMA engine can cause hangs or slow transfers. If you experience GPU hangs or degraded performance:

```bash
export HSA_ENABLE_SDMA=0
```

This is commonly needed on RDNA2 and some RDNA3 GPUs. Add it to your systemd service file or shell config if it resolves the issue.

## Performance Tips

| Tip | Impact | When to use |
|---|---|---|
| KV cache quantization (`--cache-type-k q4_0 --cache-type-v q4_0`) | ~75% KV memory savings | Always, for longer contexts |
| `-cmoe` for MoE models | Full GPU offload for non-expert layers | When model experts exceed VRAM |
| `--moe-cache-mib` | Hot expert cache on GPU | With `-cmoe`, set to available VRAM headroom |
| `--threads N` | CPU expert computation parallelism | Set to physical core count or half |
| `--flash-attn on` | Faster attention (where supported) | RDNA3 (partial), CDNA2+ (full) |
| `HSA_ENABLE_SDMA=0` | Fixes DMA hangs | RDNA2, some RDNA3 |

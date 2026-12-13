# Qwen3.5-4B Metal (`qwen3.5-4b`) <-> Mainline `ggml-metal` Backport Ideas

Model family: **Qwen3.5-4B** (`32` layers: `24` GDN + `8` Full-Attn, `D = 2560`, `FF = 9216`, `16 Q / 4 KV` GQA=4 `d_head = 256`, `16 K / 32 V` GDN `d_head = 128`, tied `Q6_K` `token_embd`).

Audited state:
- **Distilled**: Round 5 (`src/distilled/qwen3.5-4b/metal/`)
- **Mainline `ggml-metal`**: `d264076740` (after `#33915` `05446fd8bd`, `#33917` `64655fba14`, `#33978` `d0be57c5e3`, `ggml/src/ggml-metal/`)

### Performance Snapshot (Apple M4 Pro, 20 GPU cores, 48 GB unified memory, Metal 4, `Qwen3.5-4B-Q4_0.gguf`)

Back-to-back A/B on the 4K needle test (`3539` prompt tokens + `127` decode tokens, `--jinja -st -n 128 --ctx-size 32768 --ubatch-size 1024 -ngl 99 -fa on --temp 0`; mainline with default `F16` KV vs. distilled with planar `Q8_0` KV via `-ctk q8_0 -ctv q8_0`):

| Metric | Mainline `ggml-metal` (`LLAMA_DISTILLED=0`) | Distilled Metal R5 (`LLAMA_DISTILLED=1`) | Distilled vs. Mainline |
| :--- | ---: | ---: | ---: |
| Prompt eval (`pp3539`) | `4366.47 ms` (`810.50 t/s`) | **`3810.12 ms` (`928.84 t/s`)** | **`1.146x` (`+14.6%`)** |
| Decode (`tg127 @ 3.5K ctx`) | `15.04 ms/tok` (`66.49 t/s`) | **`13.91 ms/tok` (`71.90 t/s`)** | **`1.081x` (`+8.1%`)** |
| End-to-end total time | `6298.41 ms` | **`5600.65 ms`** | **`-697.76 ms` (`-11.1%`)** |
| Long-ctx prefill (`pp14129`) | `19506.30 ms` (`724.33 t/s`) | **`17183.21 ms` (`822.26 t/s`)** | **`1.135x` (`+13.5%`)** |
| Long-ctx decode (`tg63 @ 14K ctx`) | `18.31 ms/tok` (`54.62 t/s`) | **`15.32-15.58 ms/tok` (`64.2-65.3 t/s`)** | **`1.18-1.195x` (`+17.5-19.5%`)** |
| Per-seq KV Cache RAM (32K ctx) | `1024 MiB` (`F16` default) | **`544 MiB` (Planar `Q8_0`, `-ctk q8_0 -ctv q8_0`; `1024 MiB` in `F16`)** | **`-46.9%` (`-480 MiB` in `Q8_0`)** |
| Per-seq GDN `ssm_state` RAM | `48 MiB` (F32) | **`24 MiB` (F16)** | **`-50%` (`-24 MiB`)** |
| Greedy output parity | Reference | **100% identical (128/128 tok)** | Exact |

---

## Backporting Rules

When backporting any item below to mainline `ggml/src/ggml-metal/`:

1. **Port the core kernel/layout optimization, not distilled scaffolding.** Keep mainline generic over arbitrary `M`/`N`/`K`, head counts, quant types, and batch sizes, and verify with `test-backend-ops`.
2. **Respect the Apple Silicon 11-12 KB threadgroup memory occupancy cliff.** On M4 Pro (and M3/M4 family), pushing threadgroup memory past ~12 KB (e.g., 16-24 KB) drops simdgroup occupancy sharply and hurts throughput even when arithmetic intensity rises.
3. **Profile on mainline first.** Confirm the bottleneck still exists on mainline `ggml-metal` before adding complexity.

---

## Open Backport Ideas (Distilled -> Mainline `ggml-metal`)

Ordered by measured ROI on Apple M4 Pro:

### 1. Metal 4 `mpp::tensor_ops::matmul2d` `NK=64` + `sa[64*72]` Bank Padding + Native FP16 Activations [HIGHEST ROI FOR PREFILL]
- **Measured impact (M4 Pro, 4K prefill)**:
  - Doubling K-tile from `NK=32 -> NK=64` with `NRA=64, NRB=64, execution_simdgroups<4>` (`8 KB` TG mem -> `9 KB` with `+8 half` stride padding) cut GEMM barriers in half and lifted prefill by `+40 t/s` (`~180 ms`).
  - Passing native `half` activations (`half x half -> float` in `matmul2d`) avoids half-rate FP32 tensor-core execution.
  - Adding `+8 half` row-stride padding (`sa[64 * 72]`, `9 KB` TG mem) eliminated TG bank conflicts (`-10 ms`).
  - Reusing `sa` as the epilogue staging buffer in fused `ffn_gate_up + SwiGLU` enabled a single `64x64x64` `mm.run()` at `8-9 KB` TG mem instead of two `64x32x64` calls (`1533 -> 1462 ms`, `-71 ms`).
- **What is still missing in mainline (`ggml/src/ggml-metal/kernels/mul_mm_tensor.metal`)**:
  - `#33917` (`64655fba14`) added a zero-TG-mem direct `matmul2d` path for 16B-aligned `F16`/`BF16` `src0`, and `mul_mm_tensor.metal` already instantiates `*_f16` (`T1 = half`) kernels. For quantized `src0`, mainline still uses `N_MM_NK_TOTAL = 32` with `dynamic_extent` K, unpadded `sa` stride, and `F32` `src1` inputs from the graph.
- **Reference code**: `src/distilled/qwen3.5-4b/metal/shaders/gemm.metal`.
- **Mainline portability**: **Very High** (directly applicable to `mul_mm_tensor.metal`, with a `K % 64 == 0` fast-path function constant).

### 2. Chunked WY (`C=32`) GDN Prefill via Metal 4 `matmul2d` [HIGH ROI FOR PREFILL]
- **Measured impact (M4 Pro, 4K prefill, 24 GDN layers)**:
  - Replaced sequential token-by-token recurrence (`290 ms` -> `225 ms` with 128-TG split) with 2-kernel Chunked WY (`C=32`, 32x shallower serial depth):
    1. `kernel_gdn_prefill_wy_prep`: 100% parallel across `(H_v, n_chunks)`, `10.25 KB` TG mem, zero register spills, using Metal 4 `matmul2d` for `K*K^T`, `Q*K^T`, `T*kb`, `T*vb` and 32-lane parallel lower-triangular inversion `T = A^-1` in FP32.
    2. `kernel_gdn_prefill_wy_rec`: 128 TGs (`H_v x 4` row-slices), `10 KB` TG mem, keeping FP32 state `cS` in cooperative-tensor registers across all chunks and running `WS`, `QS + MD`, and `S += D^T * K_tilde` on FP16 tensor cores.
  - Cut `gdn_core` prefill from `290 ms -> ~165 ms` (and from `481 ms` initial -> `~165 ms`, `2.9x` faster).
- **Reference code**: `src/distilled/qwen3.5-4b/metal/shaders/gdn.metal`.
- **Mainline portability**: **Very High** (self-contained in `ggml-metal` `gated_delta_net` prefill kernel).

### 3. Metal 4 `matmul2d` Causal FlashAttention Prefill (`BQ=16, BKV=32, D=256`, 11 KB TG Mem) + Fused Gate [PARTIALLY LANDED / TUNING FOLLOW-UP]
- **Status in mainline (`ggml/src/ggml-metal/kernels/fa_tensor.metal`)**:
  - Mainline `fa_tensor.metal` already implements device-streaming Metal 4 `matmul2d` FlashAttention for `dk256_dv256`.
  - Remaining open work is narrowed to tuning `BQ=16, BKV=32` (`11 KB` TG mem: `sq` 8 KB + `ss` 2 KB + `sp` 1 KB) tiling for `D=256` to stay below the M4 Pro occupancy cliff, plus optional fused sigmoid gate directly in cooperative-tensor registers with zero TG round-trips.
- **Measured impact (M4 Pro, 4K prefill, 8 Full-Attn layers)**:
  - Cut `attn_fa` prefill from `315.4 ms -> 165.8 ms` (**`1.90x`** speedup, `-150 ms`).
- **Reference code**: `src/distilled/qwen3.5-4b/metal/shaders/attn.metal` (`kernel_attn_fa_prefill_gated`).
- **Mainline portability**: **High** (focused tuning follow-up in `ggml/src/ggml-metal/kernels/fa_tensor.metal` for `D=256` models like Qwen3.5).

### 4. 16-Byte-Aligned SoA `Q4_0` and `Q8_0` Weight Repacking + `half4` Decode GEMV [HIGH ROI FOR DECODE & PREFILL]
- **Measured impact (M4 Pro, 4K prefill + decode)**:
  - Repacking `Q4_0` (`18 B` unaligned AoS -> `uint4 qs[]` + `half scales[]`, zero extra RAM) and `Q8_0` (`34 B` unaligned AoS -> `uint4 qs[2]` + `half scales[]`, zero extra RAM) enables single-instruction 128-bit `uint4` loads in both decode GEMV and prefill GEMM.
  - Combined with 16-lane coalesced half-simdgroup GEMV and `half4` decode `x` vectors, lifted decode from `65.2 -> 70.9 t/s` (`205-217 GB/s` sustained DRAM bandwidth) and prefill by `+15 t/s`.
- **Reference code**: `src/distilled/qwen3.5-4b/metal/loader.mm`, `shaders/common.metal`, `shaders/gemv.metal`.
- **Mainline portability**: **Medium** (requires backend-private repacked buffer format in `ggml-metal`, analogous to `ggml-hexagon` `htp-repack` or CPU `ggml_repack`).

### 5. FP16 GDN `ssm_state` Storage with FP32 Accumulation [HIGH ROI FOR DECODE & RAM]
- **Measured impact (M4 Pro, 4K decode)**:
  - Halves `ssm_state` DRAM traffic (`96 MB/tok -> 48 MB/tok`) and per-sequence RAM (`48 MiB -> 24 MiB/seq`).
  - Lifted decode by `+0.6 t/s` (`-0.18 ms/tok`) with 100% identical greedy output (128/128 tokens) because all recurrence math stays in FP32 (`float4` in decode, FP32 cooperative tensor `cS` in prefill).
- **Reference code**: `src/distilled/qwen3.5-4b/metal/shaders/gdn.metal`, `engine.mm`.
- **Mainline portability**: **High** (add F16 recurrent state support in `llama-memory-recurrent.cpp` + `ggml-metal` GDN kernels).

### 6. Single-Dispatch Decode GDN Megakernel & GQA-4 L1-Shared 32-Split Decode FlashAttention [MEDIUM-HIGH ROI FOR DECODE]
- **Measured impact (M4 Pro, 4K decode)**:
  - Fusing `conv1d + conv_state_update + SiLU + L2-norm(Q,K) + alpha/beta/g gates + 128x128 recurrence + gated RMSNorm` into a single 32-TG kernel (`kernel_gdn_decode_fused`) runs all 24 GDN layers in **`0.55 ms/tok`** total (eliminating 6+ intermediate kernel launches and DRAM round-trips per layer).
  - Grouping all 4 Q-heads of a GQA-4 KV head into one 4-simdgroup TG (`Grid = (H_kv, 32, T)`, zero TG mem, zero barriers) shares `(K, V)` in L1 cache across the 4 Q-heads and lifted decode to **`71.53 t/s` (`13.98 ms/tok`)**.
- **Reference code**: `src/distilled/qwen3.5-4b/metal/shaders/gdn.metal`, `shaders/attn.metal`.
- **Mainline portability**: **High** for GQA-grouped L1-shared split-K decode FA; **Medium** for full GDN megakernel fusion.

### 7. Planar Split-Scale `Q8_0` KV Cache (`272 B/tok/head`) + Bounded Head-Chunked Prefill Scratch [HIGH ROI FOR DECODE & LONG-CTX RAM]
- **Measured impact (M4 Pro, 4K needle test, 32K ctx)**:
  - **KV RAM**: `1024 MiB -> 544 MiB` (**`-480 MiB` / `-46.9%`**).
  - **Decode `attn_fa` (4K ctx)**: `0.737 -> 0.606 ms/tok` (**`-0.131 ms/tok` / `-17.8%`**), lifting end-to-end 4K decode to **`71.90 t/s` (`13.91 ms/tok`, `+8.1%` over baseline)** with 100% greedy parity (128/128 tokens).
  - **Long-context (`pp14129 + tg63 @ 14K ctx`)**: `tg63` `54.62 -> 64.2-65.3 t/s` (`18.31 -> 15.32-15.58 ms/tok`, **`+17.5-19.5%`**) and `pp14129` `724.3 -> 822.3 t/s` (**`+13.5%`**, `-2.32 s`, total `-2.49 s / -12.0%`), with 100% greedy parity (64/64 tokens). At 16K-32K context, saves `-240` to `-480 MB/tok` of KV bandwidth.
  - **Bounded prefill scratch up to 34K ctx**: Mainline already dequantizes dense `Q8_0` K/V -> F16 once per layer (`fa_aux.metal:kernel_flash_attn_ext_kv_q8_0_f16`), but allocates the full `[D, ne11, n_head_kv, n_seq]` F16 K+V scratch at once. Dequantizing into bounded scratch (`buf_gdn_wy`, 34 MiB) - all 4 KV heads at once for `kv_len <= 8704` and 1 KV head at a time for `kv_len <= 34816` - keeps long-context scratch bounded while running full-speed F16 `matmul2d` FA (`928.8 t/s` at 4K, `822.3 t/s` at 14K).
- **How it works**: Store each `(h_kv, pos)` entry (`D=256`, 8 blocks of 32) as 16-byte-aligned `[256 x int8_t qs] || [8 x half scales]` (`272 B`) instead of unaligned 34B AoS `block_q8_0`. In decode FA, each lane owns 8 dims (`2 x char4`, half the DRAM bytes) inside 1 block (`lane >> 2`) and fuses `v_scale` into the softmax weight `vw = w * v_scale` for 1 extra scalar multiply.
- **Reference code**: `src/distilled/qwen3.5-4b/metal/shaders/attn.metal`, `engine.mm`.
- **Mainline portability**: **High** (improves `ggml-metal` `--cache-type-k q8_0 --cache-type-v q8_0` decode bandwidth and long-context prefill scratch footprint).

---

## Negative Results / Do NOT Backport (Empirically Tested & Reverted on M4 Pro)

| Idea | Measured Result | Why Skip |
| :--- | :--- | :--- |
| **Per-TG fused RMSNorm (`threadgroup float sx[2560]`) in GEMV** | `50.2 -> 66.9 t/s` when removed | 10 KB TG mem + 36K redundant norms per layer kills occupancy |
| **4-row `uint4` SoA `Q4_0` GEMV with `float4` `x`** | `70.5 -> 65.1 t/s` regression | Register spill; 2-row/half-SG with `half4` `x` is optimal |
| **Single `64x64x64` `ffn_gate_up` with separate `float sc[64*64]` (16 KB)** | `848 -> 830 t/s` regression | 24 KB total TG mem kills M4 Pro occupancy; aliasing `half` epilogue onto `sa` (8-9 KB) won `+16 t/s` instead |
| **Double-buffered `sa[2]` (16 KB TG mem) in Metal 4 GEMM** | `884 -> 878 t/s` regression | Exceeds 11-12 KB M4 Pro occupancy sweet spot |
| **`NRB=128` GEMM with 4 or 8 simdgroups** | `884 -> 865 / 829 t/s` regression | Higher register/TG footprint hurts occupancy vs `NRB=64, 4 SG` |
| **`BQ=32` Metal 4 FlashAttention prefill (22 KB TG mem)** | `897 -> 879 t/s` regression | Exceeds 11-12 KB occupancy cliff; `BQ=16` (11 KB) is optimal |
| **FP16 inner-loop `Q6_K` `lm_head`** | Garbled output (FP16 overflow) | `scales * q * x` exceeds 65504 before multiplying by `d`; keep F32 |
| **Decode `buf_norm` as `half` + factored `Q6_K` `lm_head`** | `71.5 -> 69.8 t/s` regression | 8-byte `half4` loads vs 16-byte `float4` loads + extra `s0..s3` regs |
| **2-row/SG (128-thread) `Q6_K` `lm_head`** | `71.5 -> 70.4 t/s` regression | Halving `x` reuse (`4x -> 2x`) hurt more than register reduction helped |
| **2D SLC tile swizzling (`strip_w=4`) in `gemm.metal`** | `929.2 -> 927.9 t/s` (-1.4 t/s) | `B` (`src_x`, 5-18 MB) already fits in M4 Pro's 24 MB SLC; scanning `y` faster reduced `A` weight L2 reuse across X-tiles |
| **64-row colocated tile-interleaved `Q4_0` (`[m64][kp]`, 2304 B/tile)** | `930.1 t/s` pp (+0.8 t/s), `71.3 t/s` tg (-0.2 t/s) | Neutral vs 16B row-major SoA; proves prefill GEMM is compute-bound (~7.6 TFLOP/s) and decode is already bandwidth-saturated (~203 GB/s) |
| **Zero-launch decode RMSNorm via `atomic_float` `sum2` in `gemv_add`** | `71.5 -> 65.0 t/s` regression | Multiplying `x * norm_w * inv_rms` inside every GEMV TG doubled L1 activation loads; standalone 1-TG `kernel_rmsnorm_f32` is nearly free (<3 us) |
| **8-row colocated 16B-aligned SoA `Q6_K` `lm_head` (1680 B/tile)** | `71.5 -> 71.0 t/s` regression (+280 ms load) | AoS `block_q6_K` `ql`/`qh` warp reads were already 32B-coalesced; splitting fields added extra address ALU per row |
| **Smaller `NRA=32, NRB=64, NK=64, 2-SG` GEMM (`4.5 KB` `sa`)** | `929.2 -> 919.0 t/s` regression | Brackets `NRA=64, NRB=64, NK=64, 4-SG` (`9 KB` `sa`) as the exact global optimum on M4 Pro from both sides |
| **`BQ=32, BKV=32` FA prefill streaming `Q` from device memory (`6 KB` TG mem)** | `928.8 -> 917.6 t/s` (-11.2 t/s) | `cO` (`32x256` F32 = 64 floats/thread) doubled register pressure + 8 KB row-stride on `tQ`; `BQ=16` (`sq` in TG mem) is optimal |
| **Hand-written MLX `steel` `simdgroup_matrix<half, 8, 8>` `Q4_0` GEMM (`9.5 KB` TG mem, `0` `transpose=true`)** | `928.8 -> 640.6 t/s` (`+1715 ms`, ~2x slower on `kernel_gemm_q4_0`) | Metal 4 `mpp::tensor_ops::matmul2d` uses hardware-scheduled tensor-op instruction stream + async device prefetch for `tBv` - NEVER replace `matmul2d` with `simdgroup_matrix` on M4+ |

---

## Already Landed in Mainline (`d264076740`)

- **`MTLDispatchTypeConcurrent` + explicit buffer barriers** (`f351f415d6`, `ggml/src/ggml-metal/ggml-metal-device.m:848,901`, `ggml/src/ggml-metal/ggml-metal-ops.cpp:159-250`): Previously Idea #7. Mainline `ggml-metal` now uses concurrent compute command encoders with dependency-tracked buffer memory barriers to overlap independent dispatches.
- **Once-per-layer dense `Q8_0 -> F16` KV prefill scratch dequant + skipping F16 scratch on non-quantized/sparse paths** (`fa_aux.metal:kernel_flash_attn_ext_kv_q8_0_f16`, `#33915` `05446fd8bd`, `#33978` `d0be57c5e3`): Dense quantized KV prefill already dequantizes once per layer into F16 scratch so `fa_tensor.metal` runs on F16 K/V, while non-quantized and sparse paths skip the extra scratch allocation.
- **Direct `F16`/`BF16` `mul_mm_tensor` path** (`#33917` `64655fba14`, `mul_mm_tensor.metal:kernel_mul_mm_tensor_direct`): Zero-TG-mem single `matmul2d` over full K for 16B-aligned `F16`/`BF16` `src0`.

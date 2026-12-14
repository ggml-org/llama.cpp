# Qwen4-35B-A3B Metal (`qwen4-35b-a3b`) <-> Mainline `ggml-metal` Backport Ideas

Model family: **Qwen4-35B-A3B** (`arch=qwen4exp`, `40` layers + optional `blk.40` MTP, `D = 2048`, `4`-stream HC `hc_low_rank = 256`, `256` MoE experts x `8` active, `30` GDN + `10` Sparse-Indexer Full-Attn, `11.52 GB` PLE table, `IQ4_NL` / `Q4_0` / `Q8_0` / `Q6_K`).

Audited state:
- **Distilled**: Round 6 + MoE-from-Flash & Top-K Ring Harvest (`src/distilled/qwen4-35b-a3b/metal/`)
- **Mainline `ggml-metal` / `llama.cpp`**: `6790357d4f` (`ggml/src/ggml-metal/`, `src/llama-moe-cache.cpp`, after `#33007` `d521ac526c` and `#34226` `4f70dda521`)

### Performance Snapshot (Apple M4 Pro, 20 GPU cores, 48 GB unified memory, 273 GB/s, Metal 4, `Qwen4-35B-A3B-IQ4_NL.gguf`)

| Workload | Mainline `ggml-metal` (`LLAMA_DISTILLED=0`) | Distilled Metal (`LLAMA_DISTILLED=1`) | Distilled vs. Mainline |
| :--- | ---: | ---: | ---: |
| Decode `T=1` (no MTP, `-c 4096 -n 128`) | `47.9 t/s` | **`53.7 t/s`** | **`+12.1%`** |
| Decode MTP `n_draft=2` (`-c 4096 -n 128`) | `51.7 t/s` | **`62.0 t/s`** (`65.3 t/s` GPU) | **`+19.9%`** |
| Decode MTP `n_draft=1` (`-n 256 --temp 0`) | - | **`63.5 t/s`** (`67.8 t/s` GPU) | Optimal on general text |
| Prefill `pp701` (`-b 512 -ub 512`) | `642.4 t/s` (`1,091 ms`) | **`680.7 t/s`** (`1,030 ms`, incl. `blk.40`) | **`+6.0%`** |
| Prefill `pp4096` (`4,089` tok, `-b 2048 -ub 2048`) | `712.4 t/s` (`5,740 ms`) | **`770.3 t/s`** (`5,308 ms`, incl. `blk.40`) | **`+8.1%`** (`+12.4%` excl. `blk.40`) |
| 16K Prompt Eval (`16,368` tok, `-c 20480 -ub 2048`) | `678.4 t/s` | **`787.3 t/s`** | **`+16.1%`** |
| 16K `T=1` Decode (`128` tok @ 16K ctx) | `45.3 t/s` | **`51.8 t/s`** (`18.84 ms` GPU) | **`+14.4%`** |

---

## Backporting Rules

When backporting any item below to mainline `ggml/src/ggml-metal/` or `llama.cpp`:

1. **Port the core kernel/algorithmic win, not distilled scaffolding.** Keep mainline generic over arbitrary shapes, quant types, and batch sizes, and verify with `test-backend-ops`.
2. **Respect the Apple M4 Pro ~10-12 KB threadgroup memory occupancy cliff.** Pushing TG SRAM past ~10-12 KB drops resident TGs/core from 3 to 1 and regresses throughput even when arithmetic intensity increases.
3. **Profile on mainline first.** Confirm the bottleneck still exists on mainline before adding complexity.

---

## Open Backport Ideas (Distilled -> Mainline)

### 1. Single-Context Fused MTP (`mtp_draft` in 1 Command Buffer) [HIGH ROI FOR MTP]
- **Measured impact**: `5.64 ms` per 2 draft tokens (`2.82 ms/draft_tok`) vs `6.72 ms` (`3.36 ms/draft_tok`) in dual-context `ggml-metal` (**-16% latency**), with **57.6% acceptance** (`mean len 2.15`, pos-0 `83.1%`, pos-1 `32.2%`) vs `56.8%` (`2.14`).
- **Why**: Eliminates the second `ctx_dft` context, host `h_nextn` round-trips, and per-draft-step command buffer / CPU sampler syncs. All `n_draft` autoregressive steps (`blk.40` + `lm_head` + on-device top-k/greedy sampling) run inside one `MTLCommandBuffer`.
- **Mainline portability**: **High** (fusing `n_draft` MTP steps + on-device argmax with `p_min` early stop into a single submission benefits `qwen35`, `qwen4exp`, and `deepseek` in `common_speculative`).

### 2. Auto-Cap Default `n_draft` for Single-Head MoE MTP [LOW EFFORT, HIGH ROI]
- **Measured impact on `Qwen4-35B-A3B-IQ4_NL`**:
  - Per-position acceptance rates: pos-0 **79-83%**, pos-1 **32-34%**, pos-2 **1.7%**, pos-3 **0.0%**.
  - Mainline lowered default `n_max` from `4 -> 3` (`common/common.h:351`) and defaulted `--spec-draft-sampling` to `greedy` (`common/common.h:359`, `common/arg.cpp`), but still does not cap `n_max` for single-head (`n_layer_nextn == 1`) MoE MTP models.
  - Distilled `n_draft` shootout (`-n 256 --temp 0 --seed 42`, M4 Pro):
    - `n_draft = 1` (`T = 2` verify): **`63.5 t/s`** (`67.8 t/s` GPU; `22.62 ms` verify + `1.91 ms` draft = `24.53 ms/round`, `1.684` tok/round).
    - `n_draft = 2` (`T = 3` verify): **`62.2 t/s`** (`66.1 t/s` GPU; `25.38 ms` verify + `3.58 ms` draft = `28.95 ms/round`, `1.939` tok/round).
    - `n_draft = 3` (`T = 4` verify, `-n 128`): **`49.8 t/s`** (`28.21 ms` verify + `5.47 ms` draft = `33.68 ms/round`, `1.83` tok/round).
    - `n_draft = 1` wins on general text; `n_draft = 2` wins on highly predictable / structured / 16K-retrieval prompts where pos-1 acceptance exceeds ~35-40%.
- **Mainline portability**: **Very High** (auto-cap default `n_draft` to `1` or `2` for `n_layer_nextn == 1` MoE MTP models in `common/speculative.cpp`).

### 3. `IQ4_NL` TG-Mem LUT in `dequantize.h` + Small-`T` Expert-ID Deduplication [HIGH ROI FOR DECODE/VERIFY]
- **`IQ4_NL` LUT placement**: Mainline `mul_mv.metal` (`mul_mv` / `mul_mv_id`) already stages `kvalues_iq4nl_f` in `shmem_f32`, but `dequantize.h` (`dequantize_iq4_nl` / `dequantize_iq4_nl_t4`, used by `mul_mv_mma`, `mul_mm`, and `mul_mm_tensor`) still indexes `constant float kvalues_iq4nl_f[16]` directly per nibble.
- **Expert-ID deduplication across `T=2..4` verify batches**: Unbatched MoE re-reads shared experts `T` times and duplicate routed experts `2-3x` across adjacent verification tokens. Grouping tokens by unique expert ID turns `verify(T=3)` MoE into a single weight pass per unique expert (~18-22 unique experts instead of 24 + 3 shared), cutting `moe_gate_up` from `9.83 ms -> 5.84 ms` (**-41%**) and sharing `moe_down` + shared-expert weights in 1 pass.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/moe.metal`.
- **Mainline portability**: **High** (applies directly to `ggml-metal` `dequantize.h` `IQ4_NL` paths and `mul_mv_id` for small batch `T=2..4`).

### 4. SoA `Q8_0`/`Q4_0` 8x8 `simdgroup_float8x8` MMA + Fused HC/`lm_head` Epilogues [HIGH ROI FOR VERIFY]
- **Measured impact**:
  - Scalar `half4` multi-token GEMV (`for (t < NT)`) is ALU-bound on Apple GPU and risks FP16 overflow on large `qwen4exp` activations.
  - Using 8x8 `simdgroup_multiply_accumulate` (`simdgroup_half8x8 * simdgroup_float8x8 -> simdgroup_float8x8`, modeled on `ggml-metal`'s `mul_mv_mma.metal` but with 100%-aligned contiguous SoA `ushort4`/`ushort2` loads and fused epilogues for `hc_combine`, `hc_down_inject_silu`, `hc_up_mix`, and `lm_head`) dropped `lm_head` `4.03 -> 2.30 ms` (**-43%**), `gdn` `9.71 -> 6.91 ms` (**-29%**), `attn` `2.58 -> 1.87 ms` (**-28%**), and `hc_mix` `5.41 -> 4.64 ms` (**-14%**), bringing single-CB `verify(T=3)` GPU time to `25.54 ms/step`.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/gemv-gemm.metal`, `shaders/hc.metal`.
- **Mainline portability**: **Medium-High** (SoA repack is medium; fused epilogues and MMA multi-token verification are high).

### 5. `Q4_0` Shadow `output.weight` + Fused 1-Pass Online-Softmax `lm_head` for MTP Drafting [HIGH ROI FOR MTP]
- **Measured impact**:
  - `92%` of `mtp_draft` bytes are reading the `540 MB` `Q8_0` `output.weight` twice (`1.08 GB`).
  - Re-quantizing a `286 MB` SoA `Q4_0` shadow copy at load time strictly for `blk.40` draft proposals (while target `verify` keeps exact `Q8_0` so target output is 100% lossless) and fusing 1-pass online-softmax chunk reduction directly into the `Q4_0` LM head (zero `buf_logits` DRAM write/read, zero `sample_reduce_chunks` dispatch) cut `mtp_draft` from **`5.78 ms -> 3.83 ms/step`** (**-34%**, 43% faster than `ggml-metal`'s `6.72 ms`) with identical acceptance rate (`65` rounds for `128` tokens), lifting wall-clock to `62.0 t/s`.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/loader.mm`, `shaders/mtp.metal`.
- **Mainline portability**: **High** (optional lower-precision shadow `output.weight` for speculative draft heads like `draft-mtp` / `eagle3` costs +286 MB on a 35B model, is 100% lossless on target distribution, and nearly doubles draft head speed).

### 6. Fused Multi-Token `gate+up` MoE & Single-Barrier HC [MEDIUM-HIGH ROI FOR VERIFY]
- **Measured impact**:
  - Fusing `wg` + `wu` in multi-token `moe_gate_up_dedup` halves activation reads.
  - Reducing all 4 HC streams in `hc_up_mix_mma` with a single `threadgroup_barrier` removes 240 barriers/step.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/moe.metal`, `shaders/hc.metal`.
- **Mainline portability**: **High** for fused `gate+up` MoE. (GDN register-resident `T`-loop is already in mainline `gated_delta_net.metal` in F32.)

### 7. Skew-Aware Dual-Path MoE (`64x64x32` Hot `matmul2d` + 8-Token Cold MMA) [HIGH ROI FOR PREFILL]
- **Measured impact**:
  - At `ubatch = 2048`, each expert averages 64 tokens (and hot experts get 100+). Emitting 16..64-token hot tiles (`kernel_moe_{gu,down}_prefill_hot_t`) using Metal 4 `matmul2d` alongside 8-token cold `simdgroup_float8x8` MMA tiles (`kernel_moe_{gu,down}_prefill_mma_t`, `RT = 1`) cut `moe_down` `1,002 -> 715 ms` (**-29%**) and `moe_gate_up` `1,555 -> 1,342 ms` (**-14%**).
  - For smaller prefill batches (`pp701`), on-device token-to-expert bucketing (`kernel_moe_prefill_group`) + 8-token MMA tiles for `IQ4_NL` (TG-SRAM LUT), `Q4_0`, `Q8_0`, and 16-weight sub-block `Q6_K` MMA (with relaxed `atomic_float` accumulation into `buf_hc_mixed` initialized by shared-expert MMA) plus Metal 4 `matmul2d` for `hc_up` and `moe_router` lifted `pp701` from `259.3 -> 680.7 t/s`.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/moe.metal`.
- **Mainline portability**: **High** (applies directly to `ggml-metal` `mul_mm_id` for skewed MoE routing at large ubatch sizes).

### 8. 8-Q-Head Tiled MMA Sparse FlashAttention + `matmul2d` Indexer Scoring [HIGH ROI FOR PREFILL]
- **Measured impact**:
  - Putting all 8 Q-heads sharing `h_kv` + `top_p[t]` into 1 TG with `simdgroup_float8x8` MMA (`kernel_attn_fa_prefill_sparse`) and upgrading indexer scoring to `64x64x64` Metal 4 `matmul2d` cut `attn` at 4K prefill from `1,005 -> <845 ms`.
  - Mainline currently routes all sparse FA (including prefill) to `kernel_flash_attn_ext_vec` (1 Q-head/TG), while `fa_aux.metal:kernel_lightning_indexer` already uses `8x8` `simdgroup_half8x8` MMA (not scalar dot-128), though not Metal 4 `matmul2d`.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/attn.metal`.
- **Mainline portability**: **High** (directly improves sparse-indexer attention prefill in `ggml-metal`).

### 9. FP16-Accumulation `matmul2d` on RMSNorm'd Projections [MEDIUM ROI FOR PREFILL]
- **Measured impact**:
  - Switching `matmul2d` accumulator `cT` to `half` strictly on unit-variance RMSNorm'd projections (`hc_down`, `hc_up`, `wqkvz`, `wqkvg`, `moe_gate_up`) shaved `74 ms` on `pp4096` (`759.7 -> 770.3 t/s`) with exact token parity.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/gemv-gemm.metal`, `shaders/moe.metal`.
- **Mainline portability**: **Medium** (safe only when inputs are unit-variance RMSNorm'd; requires graph-level tagging or opt-in flag in `ggml-metal`).

### 10. FP16 Indexer Scores + 2-Pass Radix Top-512 [MEDIUM-HIGH ROI FOR LONG-CTX DECODE]
- **Measured impact**:
  - Storing non-negative sparse-indexer scores in `half` halves `buf_idx_scores` (`128 -> 64 MB`) and cuts radix top-512 selection from 4 passes (mainline `argsort.metal:kernel_top_k_f32_i32` uses 4-pass 32-bit F32 radix) to 2 passes on 16-bit keys. Combined with parallel decode indexer scoring, cut 16K `attn` decode by **-15% (`3.26 -> 2.76 ms/step`)**, making 16K decode (`18.84 ms`) match short-context decode (`18.87 ms`).
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/attn.metal`.
- **Mainline portability**: **High** (self-contained in `ggml-metal` sparse-indexer / top-k kernels).

### 11. FP16-Only `hc_mix` Prefill Intermediate [MEDIUM ROI FOR LONG-CTX PREFILL]
- **Measured impact**:
  - Skipping the FP32 `buf_hc_xn` write in `kernel_hc_norm` during prefill and reading `buf_hc_xn_h` directly in `kernel_hc_up_mix_epilogue` saves `~7.7 GB` of DRAM traffic per 2048-token ubatch (`712 -> 787 t/s` on 16K prefill) with zero decode overhead.
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/shaders/hc.metal`.
- **Mainline portability**: **Medium** (applicable to `qwen4exp` graph in `src/models/qwen4exp.cpp` when prefill batch size is large).

### 12. Metal `MTLSharedEvent` 2-Phase Doorbell + Tail-Reclaimed Ring + Top-K Ring Harvest [HIGH ROI FOR 16-24 GB MACS]
- **Measured impact**:
  - Enables running 35B-class sparse MoE models on 16-24 GB Apple Silicon Macs within ~9.1-11.5 GiB peak footprint (`8-10 GiB` GPU expert cache) at ~540-702 t/s 4K prefill and ~31-46 t/s decode/MTP.
  - **2-phase `MTLSharedEvent` doorbell with indirect dispatch**: Encodes all 40 layers in one `MTLCommandBuffer`; Phase 1 (shared expert) overlaps CPU wakeup/lookup, Phase 2 (`HITS + SHARED` Gate+Up + Down) overlaps SSD `F_NOCACHE` `pread` of misses, and Phase 3 (`MISSES` Gate+Up + Down) uses Metal indirect threadgroup dispatch (`0` TGs on 0-miss layers) with single-signal fast path.
  - **Unified tail-carved adaptive 2/3-slot prefill ring + Top-K Ring Harvest**: Carves the prefill ring out of the tail of `cache_buf` during long-prompt prefill (choosing 2 or 3 ring slots adaptively when a 3rd slot costs zero Bresenham slabs), harvests prompt-hottest top-`K` experts of non-Bresenham layers straight from `ring_buf` in DRAM on the final ring chunk (zero extra SSD reads, rank-tiered `6/3/1/0` `clock_ref_`, `+15%` 4K MTP decode to `46.2 t/s` at 10 GiB), and reclaims 100% of the tail bytes as normal LFU-CLOCK decode cache slots (`+12-18%` decode cache capacity at the same peak memory footprint).
  - **Direct `F_NOCACHE` load + inline NEON repack**: Loading stock vanilla GGUFs via `F_NOCACHE` `pread` avoids polluting the macOS page cache with ~22 GB of cold expert weights while keeping cold load time ~1.1 s (macOS `F_NOCACHE` direct I/O on misses landed in mainline `llama-moe-cache` in `#34226` `4f70dda521`).
- **Reference code**: `src/distilled/qwen4-35b-a3b/metal/expert-cache.mm`, `engine.mm`, `loader.mm`, `shaders/moe.metal`.
- **Mainline portability**: **Medium-High** (applicable to `ggml-metal` + `llama-moe-cache` for Apple Silicon SSD-backed MoE offloading).

---

## Negative Results / Do NOT Backport (Empirically Tested & Reverted on M4 Pro)

| Idea | Measured Result | Why Skip |
| :--- | :--- | :--- |
| **Zero-copy GPU-resident PLE (`newBufferWithBytesNoCopy` on 11.52 GB PLE table)** | Pushed Metal GPU working set to `35.4 GB / 38.3 GB` on 48 GB Mac -> `~9 s` macOS page-in stalls on first token of WebUI turns | Pinning 11.52 GB of sparse PLE into the GPU page table starves macOS under real memory pressure (contradicted earlier single-process benchmark). Keep PLE in plain host `mmap` (`MADV_RANDOM` + parallel 8-chunk `dispatch_apply` CPU gather) to save 11.5 GB of GPU working set at ~0.01 ms decode / ~1-2 ms per 2048-tok ubatch |
| **Double-buffered `sa[2]` (`18 KB`) or `sX[2]+sW[2]` (`20 KB`) in `matmul2d` / Hot MoE** | `770 -> 737 t/s` regression on `pp4096` | M4 Pro drops from 3 to 1 resident TG/core above `~10 KB` TG SRAM |
| **Widening `kernel_gemm_t` to `N = 128` (`cT0 + cT1`)** | `770 -> 686 t/s` regression on `pp4096` | Accumulator register spills hurt occupancy |
| **Metal `[[function_constant]]` (`newFunctionWithName:constantValues:`) in monolithic MSL library** | `~120 s` on-demand LLVM AIR recompilation stall during prompt eval | Prefer compile-time `template <uint Dtype>` helpers (e.g., hoisting `router_dtype` outside the MoE router inner loop) over runtime function constants |
| **16-token (`RT = 2`) grouped MMA MoE prefill tiles** | `680.7 -> 518.7 t/s` regression on `pp701` | Fused `gate + up` `RT = 2` hits Apple GPU register pressure and wastes columns on tail chunks; `RT = 1` (8-token tiles) is optimal for cold MoE |
| **Dynamic local array indexing (`float a0[6]; for (t < n_tokens) a0[t] += ...`)** | `45.5 -> 35.7 t/s` regression on `verify(T=3)` | Apple GPU MSL spills dynamically indexed local arrays to thread-local DRAM; use compile-time `template <uint NT>` with `#pragma unroll` |
| **2-row x `NT` `Q8_0` multi-token GEMV in one half-simdgroup** | Register spill + redundant `NT`x `char4->half4` unpacks | Switch to 1 row/half-SG with unpack-once `half4 w[8]` (or 8x8 MMA in Item 4) |
| **1-TG MoE router (`[2048 -> 256]`)** | `3.40 ms` (23 GB/s, 19/20 GPU cores idle) | Split logits across 32 TGs + 1-TG softmax/top-8 (cuts router to `<0.3 ms`) |

---

## Already Landed / Superseded in Mainline (`6790357d4f`)

- **macOS `F_NOCACHE` direct I/O in `llama-moe-cache`** (`4f70dda521`, `#34226`, `src/llama-moe-cache.cpp`): Mainline now enables `F_NOCACHE` direct I/O on macOS/Apple (auto-enabled above `1.2 x` host RAM or via `LLAMA_MOE_CACHE_DIRECT_IO=1`). Single-CB 2-phase `MTLSharedEvent` overlap, indirect miss dispatch, and tail-carved prefill ring + Top-K harvest remain open (see Item 12).
- **Sparse QSA row-list attention on CPU/CUDA** (`d521ac526c`, `#33007`, `src/models/qwen4exp.cpp`): Replaced dense `kq_mask` with `ggml_internal_top_k_rows` + `ggml_flash_attn_ext_rows` on CPU/CUDA (Metal tiled MMA sparse FA prefill remains open; see Item 8).
- **Greedy draft sampling default** (`common/common.h:359`, `common/arg.cpp:4305-4315`): Mainline now defaults `--spec-draft-sampling` to `greedy` (`probabilistic = false`).
- **`IQ4_NL` TG-mem LUT in `mul_mv` / `mul_mv_id`** (`ggml/src/ggml-metal/kernels/mul_mv.metal:2968`): Mainline already stages `kvalues_iq4nl_f` in threadgroup memory for `mul_mv` / `mul_mv_id`; `dequantize.h` (`mul_mv_mma`, `mul_mm`, `mul_mm_tensor`) remains open (see Item 3).
- **GDN register-resident `T`-loop** (`ggml/src/ggml-metal/kernels/gated_delta_net.metal:48-53,136-203`): Mainline already keeps each GDN state row in registers (`float ls[NSG]`) across `t = 0..ne22-1` (in F32).

- **Weight-shared 4-stream `eh_proj` batching** (`a105b19246`, `#33702`, `src/models/qwen4exp.cpp:652`): Mainline now batches all 4 HC streams through `nextn.eh_proj` in a single pass instead of reading `eh_proj.weight` 4 times.
- **`MADV_RANDOM` for lazy PLE `mmap`** (`src/llama-mmap.cpp:746-748`): Mainline already applies `MADV_RANDOM` on mmap'd model files to avoid macOS sequential read-ahead amplification on random PLE row lookups.
- **Async `MTLBlitCommandEncoder` GDN snapshot rollback (superseded)** (`d35dc4d9e6`, `#31669`): Superseded in mainline by in-kernel replay for recurrent/GDN state rollback without maintaining snapshot rings.
- **Multi-TG parallel `LIGHTNING_INDEXER` dispatch** (`ggml/src/ggml-metal/ggml-metal-ops.cpp:1443-1453`): Mainline already dispatches decode sparse-indexer scoring across multiple threadgroups rather than 1 TG. Note: FP16 indexer score storage + 2-pass radix top-512 remains open (see Item 10).
- **`ml.load_mtp` gating for `blk.40`** (`src/llama-model.cpp:4304`, `src/models/qwen4exp.cpp:182`): Mainline already gates MTP layer loading and execution on `load_mtp`.
- **Live-prefix KV state checkpoints** (`src/llama-kv-cache.cpp:2435,2550`): Mainline already serializes only live KV positions rather than full `kv_cap` on state checkpoints.

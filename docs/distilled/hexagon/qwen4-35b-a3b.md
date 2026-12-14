# Qwen4-35B-A3B Hexagon Distilled Backend

The `qwen4-35b-a3b` Hexagon plugin (`src/distilled/qwen4-35b-a3b/hexagon/`) runs the 32.4 GB Qwen4-35B-A3B MoE model on 12 GB and 16 GB Snapdragon devices (`v81` and `v85`) by keeping the hot trunk in DDR and streaming routed experts on demand from UFS via `O_DIRECT`.

## Architecture Overview

- **Hot trunk (~2.5-3.0 GB, pinned in DDR)**: Hyper-Connections (HC), 30 GDN layers, 10 full-attention + sparse lightning indexer (QSA) layers, `blk.1` PLE conv/projections, shared experts, and `lm_head`. Optional `blk.40` MTP (including 256 pinned MTP experts, ~500 MB) and its GDN rollback snapshot ring (~130 MB) are only loaded/allocated when `--spec-type draft-mtp` (`params->load_mtp`) is enabled.
- **Embeddings (~2.0 GB, unpinned)**: `token_embd.weight` and `per_layer_token_embd.weight` stay on UFS and are gathered on demand via `O_DIRECT`.
- **Routed MoE experts (~28 GB, streamed from UFS)**:
  - **Prefill (`T > 32`, `Q4_EXP_MODE_RING`)**: 2-layer double-buffered ring stream aliased onto the tail of the expert cache slabs (`~1.18 GiB` after pinning outlier `blk.39` in a non-ring slab), overlapped with NPU compute via a persistent `O_DIRECT` + NEON worker pool. For both `-htp.gguf` and vanilla GGUF models, prefix-safe Bresenham full layers (`blk.0`, outlier `blk.39`, and evenly spaced interior layers) stream directly into non-ring expert cache slabs on batch 0 (`ring_cached_mask` bypass on subsequent chunks). On the final ring chunk, each layer exports its 256-expert routing histogram (`40 KiB` in `io_arena`), trims finished Bresenham slabs, and parallel-`memcpy`s the prompt-hottest top-`K` experts of non-Bresenham layers from the ring buffer in DRAM (zero extra UFS reads) with rank-tiered `6/3/1/0` LFU-CLOCK weights. During decode, 100% of the aliased ring tail is reclaimed as active LFU-CLOCK cache slots (`evict_ring_tail_slots()` keeps multi-turn prefill safe). Automatically falls back to `Q4_EXP_MODE_CACHE` (`T <= 32` slices) if the expert cache budget is under the 2-layer ring size.
  - **Decode / Verify (`T <= 32`, `Q4_EXP_MODE_CACHE`)**: 2-pool (1.69 MiB small-layer + 3.38 MiB big-layer, equal slots per layer) 4-bit saturating LFU-CLOCK DDR expert cache (~2.5-3 GB on 12 GB phones, ~6.5-7 GB on 16 GB phones). Uses a persistent doorbell thread with user-mode `Q6_dccleaninva_A` + `syncht` sync, sub-chunked parallel `pread` jobs for small miss counts (`1-4` misses split across 2-4 aligned chunks to saturate UFS queue depth), shared-expert execution overlapped ahead of the `hit_seq` doorbell wait, and atomic per-expert streaming completion (`miss_ready_lo`/`miss_ready_hi`) so NPU MoE compute overlaps with remaining UFS reads.
- **Zero-buffer `dspqueue` + early session init**: All arenas (`weights`, `exp_cache`, `state`, `scratch`, `io`) are mapped once at `qwen4_htp_start()` via `q4_session_cfg`. Only compact `q4_step_req` / `q4_step_rsp` control packets travel over `dspqueue`. Host embedding/PLE gathers coalesce sorted 4 KB `O_DIRECT` spans within a 16 KB gap (up to 128 KB/read across 32 threads for prefill, 8 threads for decode), fuse `tok_embd` + `16 * T` PLE reads into one `QD=8` dispatch during decode (`T <= 4`), and overlap prefill PLE gather asynchronously with `blk.0` (`Q4_FLAG_ASYNC_PLE` + `doorbell->ple_ready_seq`) when resident or on `arch <= v81`.
- **NPU kernels**: Pure HVX/HMX (`0` scalar libm calls, `0` in-loop float promotions, `0` in-loop software divides), lock-free split W8A8 weight rescaling and packed 1D contiguous GEMV DMAs (`Q4_0`, `IQ4_NL`, `Q8_0`), per-layer W8A8 MoE activation pre-quantization overlapped with `MOE_WAIT`, fused FP16 `SwiGLU + W8A8 mid_quant` (`hvx_vec_fast_silu_qf16` on v81+) and flat load-balanced 1-group unpacker, v81+ FP16 HC norm/SiLU (`Vqf16` + `hvx_vec_fast_silu_f16`), chunkwise HMX GDN prefill with head-major 16 KB burst DMAs, in-place FP16 conv/SiLU (`Q6_Wsf_vmpyacc_WsfVhfVhf` + 4-head batched L2Norm), and pure-`Vqf16` gated norm, 0-spill native FP16-state (`Q6_Wsf_vmpyacc_WsfVhfVhf`) GDN decode with 3-slot async state DMA (2-slot snapshot pipeline for MTP), 8-worker HVX sparse top-512 pool indexer with native FP16 pool scoring (`Q6_Wsf_vmpyacc_WsfVhfVhf`), 4-head batched `rsqrt` Q-prep, and ping-pong pool DMA, 16-row zig-zag half-tile HMX FlashAttention (`Br <= 512`, `Bc <= 1024`, 32-bit `tile_mask`, parallel mask scan, async O writeback) for prefill (`T > 4`), and native FP16 KV or zero-dequant `vrmpy` Q8_0 KV (`-ctk q8_0 -ctv q8_0`) double-buffered sparse/dense batched `T <= 4` GQA-8 HVX FlashAttention with 4-Q-head fused-rescale dealt PV for decode/verify (`0` in-loop spills).
- **Fused MTP (`blk.40`)**: On-device greedy acceptance check + `blk.40` KV catch-up + autoregressive draft fused directly into `q4_execute_step()` (1 `dspqueue` round-trip per step under `--temp 0`, transparent fallback for stochastic mismatches), 8-worker HVX top-k/greedy sampler, and O(1) GDN/PLE rollback (`Q4_GDN_SNAP_SLOTS = 4`).
- **Compact state checkpoints**: `state_seq_get_data` / `state_seq_set_data` serialize only the live prefix `0 .. n_pos - 1` (skipping empty KV capacity and rollback snapshot rings), keeping `llama-server` checkpoints small (~32 MB at short prompts).

## Vanilla GGUF vs Optional Repack (`-htp.gguf`)

The plugin loads **vanilla GGUF** files (e.g. `Qwen4-35B-A3B-IQ4_NL.gguf`) directly with zero offline conversion:

- At load time, 8 ARM threads NEON-tile the hot trunk into HTP tiled layout (large matrices like `lm_head` are tiled in 4096-row strips to keep staging RAM under 10 MB/thread).
- During decode, each cache miss dispatches `gate`, `up`, and `down` as 3 parallel jobs across the persistent IO pool (`pread_direct_aligned_view()` directly into an 8-row NEON repacker with ARM64 non-temporal `stnp` stores into `rpcmem`, avoiding intermediate copies and L2 pollution).
- During prefill, the IO pool reads contiguous expert batches and NEON-tiles into the 2-layer ring buffer.

Pre-repacked `-repacked-htp-v1.gguf` files (tagged `distilled.layout = htp-v1`) are auto-detected and use the zero-copy fast path (single contiguous `pread` per expert, ~1.7 s load time, +11-22% decode speedup). You can repack on-device or on host using the generic `llama-distilled-repack` tool (backed by the plugin's `repack_model` hook):

```sh
# Repack to a new file (~53 s on Galaxy S26+ UFS 4.0)
llama-distilled-repack -i Qwen4-35B-A3B-IQ4_NL.gguf -o Qwen4-35B-A3B-IQ4_NL-htp.gguf --options threads=8

# Or atomically replace in place (requires temporary free space for one copy)
llama-distilled-repack -i Qwen4-35B-A3B-IQ4_NL.gguf --in-place
```

Alternatively, set `LLAMA_DISTILLED_AUTO_REPACK=1` (writes `<stem>-repacked-htp-v1.gguf` and loads it) or `LLAMA_DISTILLED_AUTO_REPACK=replace` (repacks and atomically replaces the input file) when launching `llama-cli` / `llama-server`. Existing repacked files are detected and skipped as a no-op.

## Recommended Runtime Settings

- **Enable auto-repack (recommended)**: set `LLAMA_DISTILLED_AUTO_REPACK=1` (or `replace` to avoid keeping two copies) on first run, or pre-convert once with `llama-distilled-repack`. Repacking eliminates runtime CPU NEON tiling, drops load time to ~1.7 s, and adds +11-22% decode throughput.

### 16 GB Devices (`v85` / UFS 5.0)
- **Recommended config** (`LLAMA_DISTILLED_IO_THREADS=12` for vanilla GGUF, `8` for `-htp.gguf`, zero-dequant `Q8_0` KV):
  - No-MTP: `--ctx-size 65536 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0`
  - MTP (best decode throughput): `--ctx-size 65536 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 1`
- `-ctk q8_0 -ctv q8_0` uses the zero-dequant `vrmpy` decode attention path (matching or beating FP16 KV speed) while halving KV RAM -- freeing ~660 MiB at 64K context straight into the auto-sized expert cache (~300 extra slots and +2 Bresenham slabs).
- Larger `n_draft` values (`>= 3`) increase unique active experts per verify step and become UFS-bandwidth bound.

### Commercial 12 GB Devices (`v81` / UFS 4.0, e.g. Galaxy S26+)
Commercial 12 GB phones have ~3.5-6.8 GB `MemAvailable` depending on active background apps; unswappable `rpcmem` allocations must stay comfortably below the kernel OOM/watchdog threshold:
- **No-MTP (recommended)**:
  `LLAMA_DISTILLED_EXPERT_CACHE_SIZE=3G LLAMA_DISTILLED_IO_THREADS=8` with `--ctx-size 32768 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0`
- **MTP `n_draft=1`**:
  `LLAMA_DISTILLED_EXPERT_CACHE_SIZE=3G LLAMA_DISTILLED_IO_THREADS=8` with `--ctx-size 32768 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 1` (`blk.40` experts automatically unpin into the shared cache on `< 14 GB` devices, freeing ~432 MB).
- **Tight-RAM fallback**: lower `--ctx-size 16384` or `-ub 512` (saves ~120 MB scratch), or drop `LLAMA_DISTILLED_EXPERT_CACHE_SIZE` down to `2G` (minimum for 2-layer aliased ring prefill) or `512M` (cache-only fallback).
- On UFS 4.0, `LLAMA_DISTILLED_IO_THREADS=8` beats `12` by ~12% (less CPU contention once UFS 4.0 saturates).

### Environment Variables
- `LLAMA_DISTILLED_EXPERT_CACHE_SIZE`: override DDR expert cache size (accepts `K`/`M`/`G` suffix; bare number defaults to MiB; clamped to `[512M, 32G]`, e.g. `3G` or `3072M`). Default is `MemAvailable - 1536 MiB`. When all experts fit in the budget (and `LLAMA_DISTILLED_EXPERT_RESIDENT != 0`), zero-IO resident mode is enabled automatically.
- `LLAMA_DISTILLED_EXPERT_RESIDENT`: `1` (default) allows zero-IO resident preloading when all experts fit in the cache budget; `0` forces cache/ring streaming.
- `LLAMA_DISTILLED_IO_THREADS`: persistent IO/repack worker thread count (clamped to `[1, 16]`; default `12` for vanilla GGUF, `8` for `-htp.gguf`).
- `LLAMA_DISTILLED_AUTO_REPACK`: opt-in auto-repack on model load (`1` writes `<stem>-repacked-htp-v1.gguf`; `replace` atomically replaces the input file). Checks free space first and is a no-op if already repacked.
- `LLAMA_DISTILLED_PIN_MTP_EXPS`: control pinning of `blk.40` MTP experts (~432 MiB): `0` = never pin (always stream via shared expert cache), `1` = auto (default: pin on `MemTotal >= 14 GiB`, unpin on 12 GB devices), `2` = always pin.
- `GGML_HEXAGON_POWER_MODE`: DCVS/HMX power profile (`low_power_saver`, `power_saver`, `high_power_saver`, `low_balanced`, `balanced`, `high_performance`, `sustained_high_performance`, `burst` / `default`). Defaults to `burst`.
- `GGML_HEXAGON_PROFILE` / `LLAMA_DISTILLED_PROFILE`: `0` off (default), `1` per-stage wall-clock/cycles on host `stderr`, `2` Hexagon PMU counters, `3` per-worker DMA/HVX/HMX `trace-evt` output (requires `--distilled-trace` build; buffer size controlled by `GGML_HEXAGON_OPTRACE`).
- `GGML_HEXAGON_VERBOSE=1`: logs rank/arch/profile config, resident/cache arena size, small/big slot split, and hit/miss/eviction stats on exit.

## Benchmarks

Measured with `Qwen4-35B-A3B-IQ4_NL` (`-ub 2048`, FP16 KV, 4K needle-in-a-haystack prompt `-n 128`):

| Device / Config | `pp2048` | `pp4096` | `pp16384` | 4K Gen (no MTP) | 4K Gen (`n_draft=1`) | Short Gen (`n_draft=1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v85` (16 GB, UFS 5.0) - Vanilla GGUF | 417.3 t/s | 338.9 t/s | 192.8 t/s | 12.88 t/s (`tg128`) | 13.4 t/s | 17.8 t/s |
| `v85` (16 GB, UFS 5.0) - `-htp.gguf` | 605.3 t/s | 454.7 t/s | - | 15.93 t/s (`tg128`) | 14.9 t/s | 16.2 t/s |
| `v81` (Galaxy S26+ 12 GB, UFS 4.0) - Vanilla GGUF | - | 258.6 t/s (3.5K) | - | 6.32 t/s (3 GB cache) | 7.1 t/s (2.5 GB cache) | 7.6 t/s |
| `v81` (Galaxy S26+ 12 GB, UFS 4.0) - `-htp.gguf` | - | 265.2 t/s (3.5K) | - | 7.71 t/s (3 GB cache) | 8.8 t/s (3 GB cache) | 9.9 t/s |

### Lossless Kernel Optimization Validation (`sample_prompt_4096.txt`, `-repacked-htp-v1.gguf`, FP16 KV, `-c 16384 -b 2048 -ub 2048 --temp 0`)

| Device | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | NPU Decode Compute (64 tok, excl. `MOE_WAIT`) | 2534.6 ms | 2232.1 ms | **-11.9%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Decode `ATTN` / `GDN` / `MOE_EXPERTS` | 577.2 / 1046.3 / 102.7 ms | 433.6 / 906.9 / 79.1 ms | **-24.9% / -13.3% / -23.0%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | NPU Prefill Compute (3966 tok, excl. `MOE_WAIT`) | 3168.3 ms | 3079.9 ms | **-2.8%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Clean 4K `llama-completion` (`pp` / `tg`) | 788.2 / 10.94 t/s | 784.2 / 13.06 t/s | -0.5% / **+19.4%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Short MTP (`n_draft=1`, `pp` / `tg`) | 33.9 / 16.1 t/s | 43.4 / 18.5 t/s | **+28.0% / +14.9%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | NPU Decode Compute (64 tok, excl. `MOE_WAIT`) | 3137.4 ms | 2747.0 ms | **-12.4%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Decode `ATTN` / `GDN` / `MOE_EXPERTS` | 677.8 / 1277.2 / 136.7 ms | 511.6 / 1102.0 / 97.7 ms | **-24.5% / -13.7% / -28.5%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | NPU Prefill Compute (3966 tok, excl. `MOE_WAIT`) | 3788.6 ms | 3625.2 ms | **-4.3%** (`ATTN` -16.5%, `GDN` -5.1%) |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Clean 4K `llama-completion` (`pp` / `tg`) | 344.4 / 9.26 t/s | 339.6 / 10.29 t/s | -1.4% / **+11.1%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Short MTP (`n_draft=1`, `pp` / `tg`) | - | 21.6 / 16.3 t/s | exact cross-arch 4K parity |

### NPU Kernel Port (GDN/FA/W8A8/HC/QSA) & Host IO Streaming Pass (`context_4096_test.txt`, `3551` tok, `-repacked-htp-v1.gguf`, FP16 KV, `-c 16384 -b 2048 -ub 2048 -n 64 --temp 0`)

| Device | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Clean 4K `llama-completion` (`pp` / `tg`) | 705.03 / 13.95 t/s | 828.27 / 18.57 t/s | **+17.5% / +33.1%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Prefill `GDN` / `MOE_WAIT` | 522.7 / 1706.7 ms | 415.9 / 1284.1 ms | **-20.4% / -24.8%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Decode `MOE_WAIT` / Host Gather | 29.56 / 2.80 ms/tok | 14.12 / 0.57 ms/tok | **-52.2% / -79.6%** |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Q8_0 KV 4K (`-n 256`, `pp` / `tg`) | - | 825.85 / 17.54 t/s | all 4 secrets verbatim |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | 12 GB phone sim (`3072 MiB` cache, `pp` / `tg`) | - | 745.38 / 11.60 t/s | exact greedy match |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Short MTP (`n_draft=1`, `pp` / `tg`) | 43.4 / 18.5 t/s | 45.9 / 24.9 t/s | **+5.8% / +34.6%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Clean 4K `llama-completion` (`pp` / `tg`) | 307.38 / 10.28 t/s | 428.40 / 13.82 t/s | **+39.4% / +34.4%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Prefill `GDN` / `MOE_WAIT` | 636.2 / 7456.5 ms | 525.7 / 4533.7 ms | **-17.4% / -39.2%** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Decode `MOE_WAIT` / Cache Hit Rate | 36.43 ms/tok / 84.1% | 19.04 ms/tok / 89.6% | **-47.7% / +5.5 pp** |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Q8_0 KV 4K (`-n 256`, `pp` / `tg`) | - | 427.10 / 13.19 t/s | all 4 secrets verbatim (`94.7%` hit) |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Short MTP (`n_draft=1`, `pp` / `tg`) | 21.6 / 16.3 t/s | 22.6 / 18.7 t/s | **+4.6% / +14.7%** |

### Prefill MoE, Gather/Async-PLE, & Zero-Dequant Q8_0 Decode FA Pass (`context_4096_test.txt`, `3551` tok, `-repacked-htp-v1.gguf`, `-c 16384 -b 2048 -ub 2048 --temp 0`)

| Device | Metric | Before | After | Delta |
| --- | --- | ---: | ---: | ---: |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | FP16 KV 4K (`-n 64`, `pp` / `tg`) | 828.3 / 18.57 t/s | 867.5-876.1 / 17.82-18.56 t/s | **+4.7% to +5.8%** PF (`MOE_EXPERTS` -17.2%, `DC ATTN` -11.5%) |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | Q8_0 KV 4K (`-n 256`, `pp` / `tg`) | 825.9 / 17.54 t/s | 865.1-875.8 / 18.27-18.55 t/s | **+4.7% to +6.0%** PF / **+4.2% to +5.8%** DC (`DC ATTN` 5.31 ms/tok) |
| `v85` (16 GB, 12 MB VTCM, UFS 5.0) | 12 GB phone sim (`3072 MiB` cache, `pp` / `tg`) | 745.4 / 11.60 t/s | 783.0 / 11.64-12.36 t/s | **+5.0%** PF / up to **+6.6%** DC |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | FP16 KV 4K (`-n 64`, `pp` / `tg`) | 428.4 / 13.82 t/s | 449.9-450.5 / 13.52-14.93 t/s | **+4.9%** PF (`MOE_EXPERTS` -16.3%, `DC ATTN` -10.1%) |
| `v81` (24 GB, 8 MB VTCM, UFS 4.0) | Q8_0 KV 4K (`-n 256`, `pp` / `tg`) | 427.1 / 13.19 t/s | 449.8-450.7 / 14.09-14.58 t/s | **+5.3% to +5.5%** PF / **+6.8% to +10.5%** DC (`DC ATTN` 6.92 ms/tok) |

### Tail-Aliased Ring, Outlier Pinning, Vanilla Bresenham & Top-K Ring Harvest (`context_4096_test.txt`, `3529` tok, `-c 65536 -ub 2048 -n 128`, `--spec-type draft-mtp --spec-draft-n-max 1`, `llama-cli --jinja -st`)

| Device | Format / Budget | Before (`pp` / `tg`) | After (`pp` / `tg`) | Cache Stats |
| --- | --- | ---: | ---: | --- |
| `v85` (16 GB, UFS 5.0) | `-repacked-htp-v1.gguf` (auto `~6.1 GiB`) | 673.4 / 20.1 t/s | **745.8 / 23.0 t/s** (**+10.8% / +14.4%**) | `2,740` slots, `80.3%` hit, `ring_read=71 / cached=9`, `harvested=1,613` (`129 ms`) |
| `v81` (24 GB, UFS 4.0) | `-repacked-htp-v1.gguf` (auto `~13.7 GiB`) | - | **382.5 / 21.3 t/s** | `6,129` slots, `89.9%` hit, `ring_read=58 / cached=22`, `harvested=2,488` (`343 ms`) |

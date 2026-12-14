# Qwen4-35B-A3B Hexagon (`qwen4-35b-a3b`) <-> Mainline `ggml-hexagon` Backport Ideas

Model family: **Qwen4-35B-A3B** (`arch=qwen4exp`, `40` layers + optional `blk.40` MTP, `D = 2048`, `4`-stream HC `hc_low_rank = 256`, `256` MoE experts x `8` active, `30` GDN + `10` Sparse-Indexer Full-Attn, `11.52 GB` PLE table, `IQ4_NL` / `Q4_0` / `Q8_0` / `Q6_K`, streamed from UFS on 12-16 GB Snapdragon `v81`/`v85` phones).

Audited state:
- **Distilled**: `src/distilled/qwen4-35b-a3b/hexagon/`
- **Mainline `ggml-hexagon` / `llama.cpp`**: `6790357d4f` (after `#33007` `d521ac526c`, `#33565` `e339c7d31d`, `#34038` `e58e016242`, `#34144` `4a31d3ebe5`, `#34226` `4f70dda521`, `#34453` `8b80239087`, `#34467` `65c49a2e29`, and `#34506` `8612d68197`)

---

## Backporting Rules

When backporting any item below to mainline `ggml/src/ggml-hexagon/` or `llama.cpp`:

1. **Port the core optimization, not distilled scaffolding.** Keep mainline generic over arbitrary shapes, quant types, and batch sizes, and verify with `test-backend-ops`.
2. **Reuse mainline infrastructure:** `work-queue.{h,c}`, `dma-queue.h` / `dma-pipeline.h`, `hmx-queue.{h,c}`, `ctx->ddr_spad_base` (keep worker stacks under 16 KB), and `src/llama-moe-cache.cpp`.
3. **Profile on mainline first.** Confirm the bottleneck still exists on mainline before adding complexity.

---

## Open Backport Ideas (Distilled -> Mainline `ggml-hexagon` / `llama.cpp`)

### 1. Batched `T <= 4` Decode/Verify Split-KV HVX FlashAttention, Zero-Dequant `vrmpy` Q8_0 KV, & 4-Q-Head Dealt PV [HIGH ROI FOR MTP & SPARSE ATTN]
- **Why it matters**:
  - Mainline `flash-attn-ops.c` currently restricts `can_split_kv` strictly to `neq1 == 1`, so speculative/MTP verify steps (`T = 2..4`) lose split-KV acceleration across the 8 HVX workers.
  - Mainline `#33007` (`d521ac526c`) replaced dense `kq_mask` with `ggml_internal_top_k_rows` + `ggml_flash_attn_ext_rows` on CPU/CUDA (not yet Hexagon), while `qwen4-attn.c` gathers only the top-K pool blocks directly during `T <= 4` decode/verify (`q4_attn_fa_{f16,q8}_sparse_split_worker`) with ping-pong double-buffered sparse KV DMAs, native 2-head FP16 QK (`q4_fa_f16_qk_dot32_2h`) or zero-dequant `vrmpy` Q8_0 QK (`q4_fa_q8_dot32_f32`) + 1x V block FP16 dequant, vectorized FP32 online softmax producing packed FP16 `P` in registers, and 4-Q-head fused-rescale dealt PV (`q4_fa_pv_accum_256_4h_dealt` + `q4_fa_undeal_o_8h`, `0` in-loop spills). This makes Q8_0 KV decode `ATTN` faster than FP16 KV on both v85 (`5.31` vs `5.45 ms/tok`) and v81 (`6.92` vs `7.12 ms/tok`), lifting Q8_0 `-n 256` decode by `+4.2% to +10.5%`.
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/npu/qwen4-attn.c` (`q4_fa_f16_qk_dot32_2h`, `q4_fa_q8_dot32_f32`, `q4_fa_softmax_head_f32`, `q4_fa_pv_accum_256_4h_dealt`, `q4_attn_fa_{f16,q8}_{dense,sparse}_split_worker`).
- **Mainline portability**: **High** (extend `can_split_kv` in `ggml/src/ggml-hexagon/htp/flash-attn-ops.c` to `neq1 <= 4`, add zero-dequant `vrmpy` Q8_0 QK + 4-head dealt PV, and add a direct top-K index gather path for sparse FA).

### 2. Hexagon-Aware MoE Streaming: Inline `O_DIRECT` -> NEON Repack-on-Miss (`stnp` -> `rpcmem`) + 2-Layer Prefill Ring [HIGHEST ROI FOR ON-DEVICE LARGE MoE]
- **Why it matters**:
  - Mainline `src/llama-moe-cache.cpp` (`#34038`) supports host MoE caching with `O_DIRECT` reads, but has no Hexagon/HTP tiled repacking awareness (`htp-repack` expects tiled weights in `rpcmem`, not raw GGUF layouts) and no 2-layer prefill ring buffer.
  - `qwen4-35b-a3b` streams 28 GB of routed experts on 12-16 GB phones by reading `O_DIRECT` aligned views (`pread_direct_aligned_view`) directly into an 8-row NEON repacker using ARM64 non-temporal `stnp` stores into `rpcmem` (avoiding intermediate copies and L2 pollution), with an optional 2-layer double-buffered prefill ring (`Q4_EXP_MODE_RING`) and zero-copy pre-repacked `-htp.gguf` fast path.
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/host/expert-cache.cpp`, `host/repack.h`, `host/loader.cpp`, `host/repack-gguf.cpp`.
- **Mainline portability**: **Medium** (requires a backend repack hook on cache miss in `src/llama-moe-cache.cpp` and `rpcmem`-backed cache pools in `ggml-hexagon`).

### 3. Per-Expert Atomic Streaming Overlap (NPU Compute <-> UFS Read Doorbell) [HIGH ROI FOR DECODE]
- **Why it matters**:
  - Instead of waiting for all missed experts of a layer to finish loading from UFS before launching `MUL_MAT_ID`, `expert-cache.cpp` flips per-expert readiness bits (`miss_ready_lo`/`miss_ready_hi`) in a shared doorbell while `qwen4-moe.c` polls them on the NPU via user-mode `Q6_dccleaninva_A` + `syncht`.
  - This overlaps NPU expert GEMV with the remaining UFS reads for the same layer, hiding flash latency behind compute.
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/common/qwen4-protocol.h`, `host/expert-cache.cpp`, `npu/qwen4-moe.c`, `npu/htp-base.h`.
- **Mainline portability**: **Medium** (can be integrated into `ggml-hexagon` `MUL_MAT_ID` when paired with `llama-moe-cache` async expert fills).

### 4. Fused On-NPU MTP Greedy/Top-K Sampling & Acceptance [MEDIUM-HIGH ROI FOR MTP]
- **Why it matters**:
  - Mainline `ggml-hexagon` has standalone `HTP_OP_ARGMAX` and `HTP_OP_TOP_K`, but `draft-mtp` still runs a dual-context host loop with per-step FastRPC round-trips.
  - Running the 8-worker HVX top-k/greedy sampler (`q4_mtp_sample_logits`, `q4_mtp_argmax_logits`), on-device greedy acceptance check, and `blk.40` draft step inside one `dspqueue` step eliminates host round-trips during speculative decode.
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/npu/qwen4-mtp.c`.
- **Mainline portability**: **Medium** (benefits from mainline single-context MTP support in `common/speculative.cpp`).

### 5. Native FP16-to-FP32 Shuffled-Lane FMA (`Q6_Wsf_vmpyacc_WsfVhfVhf`) for Hyper-Connections, SwiGLU, & Indexer [HIGH ROI, TRIVIAL PORT]
- **Why it matters**:
  - On `v79+`, `q4_hc_mix4_compute_vecs` replaces 8x `hvx_vec_f16_to_f32` + 8x FP32 mul + 6x FP32 add with 1x `Q6_Wsf_vmpy_VhfVhf` + 3x `Q6_Wsf_vmpyacc_WsfVhfVhf` + `hvx_vec_f32_to_f16_shuff` (eliminating all `vshuff`/`vdeal` and 11 in-loop spills, cutting prefill `HC_MIX` by `-5.8%`).
  - Similarly, `q4_hc_norm_worker` uses `Q6_Wsf_vmpyacc_WsfVhfVhf` for RMS sum-of-squares + v81+ `Vqf16` weight scaling, `q4_hc_silu_worker` uses v81+ `hvx_vec_fast_silu_f16` (`27 -> 4` spills), `q4_idx_score_pools_worker` pre-packs `sq_f16` once to score pools directly from FP16 via `Q6_Wsf_vmpyacc_WsfVhfVhf`, `q4_idx_hmx_qprep_tok` batches 4 heads into 1 `hvx_vec_rsqrt_f32` (`12 -> 0` spills), and `q4_fa_online_softmax_batch` uses v81+ `hvx_vec_exp2_neg_f16` (`14 -> 0` V-roundtrip spills, `-35%` HVX ops).
  - `q4_moe_swiglu_worker` / `q4_hc_combine_*` use `_shuff` FP16<->FP32 helpers + paired sigmoid (paired F32 sigglu sigmoid and native F16 `silu` landed in `#34453` `8b80239087`; HC mix/norm, indexer FP16 scoring, 4-head batched `rsqrt`, and `hvx_vec_exp2_neg_f16` FA batch softmax remain open).
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/npu/qwen4-hc.c`, `npu/qwen4-attn.c`, `npu/qwen4-moe.c`, `npu/hvx-ops.h`.
- **Mainline portability**: **High** (drop-in HVX improvement for `ggml/src/ggml-hexagon/htp/dsv4-hc-ops.c`, `lightning-indexer-ops.c`, `flash-attn-ops.c`, `norm-ops.c`, and `glu-ops.c`).

### 6. UFS-Saturating Host IO Patterns: Coalesced `O_DIRECT` Gather, Sub-Chunked Miss Reads, & Ring-to-Cache Slab Reuse [HIGHEST ROI FOR UFS-STREAMED MoE]
- **Why it matters**:
  - **Coalesced `O_DIRECT` embedding/PLE gather**: sorting requested row IDs, deduplicating identical rows, coalescing 4 KB aligned pages within a 16 KB gap up to 128 KB across 32 threads for prefill (8 threads for decode), and fusing `tok_embd` + `16 * T` PLE reads into a single `QD=8` dispatch during decode cut host gather time by `-80%` on decode (`2.80 -> 0.57 ms/tok` v85) and `-60%` on prefill (`~375 -> ~149 ms` v85). Overlapping prefill PLE gather with `blk.0` via `Q4_FLAG_ASYNC_PLE` adds another `-60 to -110 ms` on UFS 4.0 (`v81`) and resident setups (kept synchronous on UFS 5.0 streaming where concurrent random+sequential UFS reads contend).
  - **Sub-chunked decode miss reads + shared-expert overlap**: when only 1-4 experts miss on `-htp.gguf`, splitting each 1.7-3.4 MiB expert read into 2-4 aligned parallel `pread` jobs (with atomic countdown before flipping `miss_ready`) keeps UFS queue depth saturated; running `shared_expert` ahead of the `hit_seq` spin hides host lookup and initial flash latency. Together these cut decode `MOE_WAIT` by `-48%` to `-52%`.
  - **Tail-aliased prefill ring, outlier `blk.39` pinning, vanilla Bresenham & Top-K Ring-to-Cache Prefill Harvest**: aliasing the 2-layer prefill ring onto the tail of the cache slabs (`~1.18 GiB` after pinning outlier `blk.39`) reclaims 100% of ring memory as decode LFU-CLOCK slots (`+23% to +60%` more decode slots at 4-8 GiB budgets). Prefix-safe Bresenham slabs cache full layers across multi-chunk prefill for both vanilla and `-htp.gguf` models (`ring_cached_mask`), and on the final ring chunk each layer exports its 256-expert routing histogram (`40 KiB` in `io_arena`), trims finished Bresenham slabs, and parallel-`memcpy`s the prompt-hottest top-`K` experts of non-Bresenham layers from the ring buffer in DRAM (zero extra UFS reads) with rank-tiered `6/3/1/0` `clock_ref_` weights (lifting 64K MTP v85 from `673.4 / 20.1 t/s` to `745.8 / 23.0 t/s` F16 KV and `749.1 / 24.1 t/s` Q8_0 KV).
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/host/loader.cpp`, `host/expert-cache.cpp`, `host/engine.cpp`, `npu/qwen4-moe.c`.
- **Mainline portability**: **High** for `src/llama-moe-cache.cpp` (sub-chunked `O_DIRECT` miss reads, cold-marked prefill slab caching, and coalesced host embedding gather).

### 7. Prefill MoE W8A8 Pre-Quantization, Fused `SwiGLU + Mid-Quant` (`hvx_vec_fast_silu_qf16`), & Flat 1-Group Unpacker [HIGH ROI FOR PREFILL MoE]
- **Why it matters**:
  - In `MUL_MAT_ID` prefill, quantizing each token's `x_in` row once per layer (before `MOE_WAIT`) instead of once per active expert (`8x` redundant FP16->W8A8 work) halves activation gather DMA (`u8` vs `f16`) and replaces per-expert quant with a 4-`vdeal` pack while overlapping `Gate[0..7]` weight DMA with packing.
  - Fusing FP16 `SwiGLU` (`hvx_vec_fast_silu_qf16` on v81+) directly with W8A8 `mid_quant` in a single SPMD dispatch and using a flat load-balanced 1-group paired unpacker (96 vs 139 packets) cut prefill `MOE_EXPERTS` by `-17.2%` on v85 (`-200.8 ms`) and `-16.3%` on v81 (`-230.5 ms`).
- **Reference code**: `src/distilled/qwen4-35b-a3b/hexagon/npu/qwen4-moe.c`, `npu/qwen4-hmx.c`.
- **Mainline portability**: **Medium-High** (applicable to `ggml/src/ggml-hexagon/htp/matmul-hmx-w8a8.c` `MUL_MAT_ID` prefill and `glu-ops.c` fused W8A8 down-proj).

---

## Already Landed in Mainline (`6790357d4f`)

| Item | Landed Commit(s) / Location | Notes |
| :--- | :--- | :--- |
| Native F16 `ssm-conv4`, in-place F16 `silu`, & paired F32 sigglu sigmoid | `8b80239087` (`#34453`: `glu-ops.c`, `ssm-conv.c`) | Paired sigmoid and native F16 conv/silu landed; HC/indexer/FA `vmpyacc` items remain open |
| Sparse QSA row-list attention (`ggml_internal_top_k_rows` + `ggml_flash_attn_ext_rows`) | `d521ac526c` (`#33007`: `src/models/qwen4exp.cpp`) | Landed on CPU/CUDA; Hexagon `flash-attn-ops.c` direct top-K gather and `T <= 4` split-KV remain open |
| Hyper-Connections (`PRE`, `POST`, `COMB`) | `e339c7d31d` (`#33565`: `ggml/src/ggml-hexagon/htp/dsv4-hc-ops.c`) | Full HC op family on Hexagon NPU |
| Sparse indexer & top-K mask | `ggml/src/ggml-hexagon/htp/lightning-indexer-ops.c`, `top-k-mask-ops.c` | `HTP_OP_LIGHTNING_INDEXER` and `HTP_OP_TOP_K_MASK` on NPU |
| On-NPU `ARGMAX` / `TOP_K` | `ggml/src/ggml-hexagon/htp/` | Standalone `HTP_OP_ARGMAX` and `HTP_OP_TOP_K` ops |
| Host MoE cache with `O_DIRECT` / macOS `F_NOCACHE` | `e58e016242` (`#34038`), `4f70dda521` (`#34226`: `src/llama-moe-cache.cpp`) | Multi-threaded direct-IO host cache; Hexagon HTP repack-on-miss, per-expert overlap, and tail-aliased prefill ring/harvest remain open |

# Qwen3.5-4B Hexagon (`qwen3.5-4b`) <-> Mainline `ggml-hexagon` Backport Ideas

Model family: **Qwen3.5-4B** (`32` layers: `24` GDN + `8` Full-Attn, `D = 2560`, `FF = 9216`, `16 Q / 4 KV` GQA=4 `d_head = 256`, `16 K / 32 V` GDN `d_head = 128`, tied `token_embd`, `mdev` row-split `N_NPU = 1, 2, 4`).

See also [Optimization Plan](qwen3.5-4b-plan.md) and [Architecture & Build Guide](qwen3.5-4b.md).

Audited state:
- **Distilled**: `src/distilled/qwen3.5-4b/hexagon/`
- **Mainline `ggml-hexagon`**: `6790357d4f` (after `#33831` `7258196bf3`, `#33861` `845648f8a0`, `#34144` `4a31d3ebe5`, `#34453` `8b80239087`, `#34467` `65c49a2e29`, and `#34506` `8612d68197`, `ggml/src/ggml-hexagon/`)

### Performance Snapshot (v85 12 MB VTCM & v81 8 MB VTCM, `HTP0`, `Qwen3.5-4B-Q4_0`)

Measured back-to-back with `llama-bench --device HTP0 -fa 1 -b 2048 -ub 2048 -ngl 99 -t 6 -r 3` (`--hex-oppoll=1`) after Waves 1-4 (post `#33581`, `#33741`, `#33831`, `#33861`, `#34144`, `#34257`):

| Test | v85 Mainline | v85 Distilled | v85 Gain | v81 Mainline | v81 Distilled | v81 Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | `5015.2 t/s` | **`5907.5 t/s`** | **`+17.8%`** | `3294.4 t/s` | **`4012.3 t/s`** | **`+21.8%`** |
| `pp2048` | `4795.8 t/s` | **`5824.9 t/s`** | **`+21.5%`** | `3448.8 t/s` | **`4436.6 t/s`** | **`+28.6%`** |
| `pp4096` | `4292.7 t/s` | **`5147.3 t/s`** | **`+19.9%`** | `3097.2 t/s` | **`3861.0 t/s`** | **`+24.7%`** |
| `tg128` (`d=0`) | `30.25 t/s` | **`32.54 t/s`** | **`+7.6%`** | `22.96 t/s` | **`24.85 t/s`** | **`+8.2%`** |
| `pp512 @ d4096` | `3611.2 t/s` | **`4265.7 t/s`** | **`+18.1%`** | `2569.8 t/s` | **`3169.5 t/s`** | **`+23.3%`** |
| `pp2048 @ d4096` | `3538.4 t/s` | **`4225.0 t/s`** | **`+19.4%`** | `2496.1 t/s` | **`3073.9 t/s`** | **`+23.2%`** |
| `pp4096 @ d4096` | `3375.1 t/s` | **`4000.1 t/s`** | **`+18.5%`** | `2363.7 t/s` | **`2841.8 t/s`** | **`+20.2%`** |
| `tg128 @ d4096` | `28.53 t/s` | **`31.04 t/s`** | **`+8.8%`** | `21.66 t/s` | **`23.51 t/s`** | **`+8.5%`** |

*(4-NPU `HTP0[0-3]` @ 1709 MHz row-split distilled: `270.29 ms` / `14710.3 t/s` 4K prefill, `14.24 ms/tok` / `70.23 t/s` 4K decode, `~980 ms` load.)*

---

## Backporting Rules

When backporting any item below to mainline `ggml/src/ggml-hexagon/`:

1. **Port the core optimization, not distilled scaffolding.** Understand *why* it is faster (e.g., FP16 `ssm_state`, 2-group GDN ping-pong, `vscatter`-free `phase6`, 8-head batched `RMSNorm_128`, spill-free HVX loops) and re-implement only that core cleanly.
2. **Reuse mainline infrastructure unconditionally:**
   - Threading & sync: `work-queue.{h,c}` (`work_queue_run`, lock-free `seqn` + barrier).
   - DMA & HMX queues: `dma-queue.h` / `dma-pipeline.h` and `hmx-queue.{h,c}`.
   - Scratch & stack hygiene: `ctx->ddr_spad_base` (stay within 16 KB worker stack), zero `Q6_R_vextract_VR` in hot loops, zero in-loop `--swdiv`/`--promotions`.
   - Host/kernel contract: `htp-kparams.cpp`, `htp-lower.cpp`, `htp-fusion.cpp`, and `htp_tensor_mdev_partition`.
3. **Keep it generic and minimal.** Mainline must handle arbitrary `K`/`N`/`M`/head counts, F16/F32, `mdev`, and pass `test-backend-ops`.
4. **Profile on mainline first.** Confirm the bottleneck still exists on mainline before adding complexity.

---

## Open Backport Ideas (Distilled -> Mainline `ggml-hexagon`)

After `#33581`, `#33741`, `#33831`, `#33861`, `#34144`, `#34453`, `#34467`, and `#34506`, the remaining open backport items are ordered by ROI below:

### 1. Multi-NPU 8-Thread Strided `conv1d` in `ssm-conv.c` [MEDIUM-HIGH ROI FOR MULTI-NPU PREFILL]
- **Measured impact (HTP v85, 4K prefill)**:
  - On multi-NPU where a rank owns fewer Q/K/V heads, `hvx_gdn_conv4_strip_strided_f16` keeps all 8 HVX workers busy instead of idling excess workers.
- **What is still missing in mainline (`ssm-conv.c`)**:
  - `#34144` (`4a31d3ebe5`) added `n_t` tiling and `dma_pipe_io_run` to standalone `SSM_CONV`, `#34453` (`8b80239087`) added fast native F16 `ssm-conv4` and in-place `silu`, and `#34506` (`8612d68197`) fused L2Norm (`RMS_NORM+SCALE`) into the staged `SSM_CONV` epilogue pipeline. Still missing in `ssm-conv.c`: 8-thread strided `conv1d` splitting across tokens when per-rank multi-NPU head count is small.
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/qwen35-gdn.c`.
- **Mainline portability**: **Very High** (self-contained in `ggml/src/ggml-hexagon/htp/ssm-conv.c`).

### 2. FP16 GDN `ssm_state` Storage with FP32 HVX/HMX Accumulation [HIGH ROI FOR DECODE & RAM]
- **Measured impact (HTP v85, 4K prompt + 127 decode)**:
  - `GDN_CONV_REC` decode: `1214.1 -> 816.7 us/tok` (**`-397.4 us/tok` / `-32.7%`**) with FP16 state storage, and further down to **`717 us/tok`** (**`-100 us/tok`**) on v79+ via single-pass native `Q6_Wsf_vmpyacc_WsfVhfVhf` (`S.k` and `S.q` dot products directly on FP16 state rows, pulling scalar `vgate` out of the dot products and eliminating the 4 KB `tmp_f32` VTCM round-trip).
  - Halves `ssm_state` DDR traffic (`96 MB/tok -> 48 MB/tok`) and saves **`-24 MiB/seq`** RAM (`48 -> 24 MiB/seq`).
  - **Accuracy**: 100% exact 4K greedy parity (0 token diff across 128 tokens).
- **How it works**: Store `ssm_state[24][n_seq][32][128][128]` as FP16 in DDR. Prefill unpacks F16->F32 once on load and clamps F32->F16 once on store. Decode stages each 8-row block in a 4 KB VTCM FP32 buffer so decay+dot and delta-update+dot run in FP32 with a single clamped FP16 writeback per token (0 spills).
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/qwen35-gdn.c`, `npu/qwen35-decode.c`.
- **Mainline portability**: **High** (add FP16 `state` tensor support in `ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c` + allow F16 recurrent state in `llama-memory-recurrent.cpp`).

### 3. `T_q = 1` Decode FlashAttention: 2-Q-Head QK, 4-Q-Head Dealt PV & Planar `Q8_0` KV [HIGH ROI FOR DECODE & LONG CTX]
- **Measured impact (HTP v81/v85, 4K-16K decode)**:
  - **2-Q-head fused FP16 QK dot + 4-Q-head 2-pass dealt PV accumulation**: Cut `ATTN_FA_GATE` **`-81.7 us/tok` (`-4.5%`, `1826 -> 1745 us/tok`)** on top of split-KV (`q35_dec_fa_qk_dot32_2h_f16`, `q35_dec_fa_pv_accum_256_4h_dealt`, once-per-layer `q35_dec_fa_undeal_vkq_4h`).
  - **Planar split-scale `Q8_0` KV + zero-dequant `vrmpy` QK**: Cut 4K `ATTN_FA_GATE` **`1.62x`** (`315 -> 194 us`), `tg64 @ d16384` `+7.1%` (`-3.9 ms/tok`), KV RAM `-46.9%` (`1024 -> 544 MiB`).
  - **4-head dealt PV `Q6_Vh_vsplat_R` + 4-deep KV ring (`n_buf = 4`) + decoupled K+mask/V pops + once-per-block `k_d` F16->F32**: Cut 3.5K Q8_0 `ATTN_FA_GATE` `1.21 -> 1.09 ms` (`-0.12 ms/tok`) and overlapped `ATTN_OUT` prefetch (`0.46 -> 0.32 ms`, `-0.14 ms/tok`).
- **What is still missing in mainline (`flash-attn-ops.c`)**: Single-NPU split-KV and dealt-PV helpers already exist in `flash-attn-ops.c`, but `flash_attn_ext_f16_split_kv_thread` still does per-head QK (not 2-Q-head fused QK / 4-Q-head 2-pass dealt PV across GQA heads), and dequantizes `Q8_0` K/V to FP16 instead of `vrmpy` QK + GQA-amortized V dequant.
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/qwen35-decode.c`.
- **Mainline portability**: **High** for 2-Q-head QK and 4-Q-head dealt PV (applies directly to F16 KV); **Medium** for planar `Q8_0` KV (requires repacked KV cache layout).

### 4. Multi-NPU `mdev` Row-Split & Zig-Zag Causal FA Balancing [HIGH ROI FOR 4B MULTI-NPU]
- **Measured impact (4x HTP @ 1709 MHz, 4K prompt + 127 decode)**:
  - **Prefill**: `345.12 ms` (`11521 t/s`) -> **`270.29 ms` (`14710.3 t/s`, `+27.7%`)** via 8-thread `conv1d` + `dual_hvx` GDN (`140.5 -> 62-76 ms`) and zig-zag 2-slice causal FA balancing (`285.6 -> 270.3 ms`, `-15.3 ms` by eliminating the `15.4 ms` triangular causal skew between `HTP0` and `HTP3`).
  - **Decode**: `17.05 ms/tok` (`58.64 t/s`) -> **`14.24 ms/tok` (`70.23 t/s`, `+19.8%`)** via 8-way split-KV FA (`2.31 -> 0.78 ms/tok`, `2.96x`).
- **How it works**:
  - Split prefill along tokens/heads (`q35_mdev_partition`, `t_align = 32`) and decode along output rows + `AllGather` (`q35_comm_t1_allgather_slice` + `q35_comm_t1_read_full` over ping-pong slots in `comm_arena`). Zero prefill AllReduce, zero weight sharding, single skel binary per arch.
  - **Zig-zag 2-slice prefill FA**: Partition `T` into `2 * n_npu` 32-aligned slices and assign each rank mirror slices `{rank, 2*n_npu - 1 - rank}` + post-FA barrier so all ranks have equal causal KV work. Note: mainline `flash-attn-ops.c` already prefers `HTP_FA_FLAG_HEAD_SPLIT` when `n_kv_heads % mdev_count == 0` (which has no causal skew), so zig-zag balancing applies specifically to Q-block splits (`HTP_FA_FLAG_TEAM_SPLIT` / fallback).
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/qwen35-npu.h`, `qwen35-step.c`, `qwen35-decode.c`, `hexagon/host/{engine,driver}.cpp`.
- **Mainline portability**: **Medium-High** (zig-zag causal Q-block partitioning applies cleanly to `ggml-hexagon` `mdev` `flash-attn-ops.c`).

### 5. Fused W8A8 `Q/K_norm + RoPE_neox_64` Epilogue & On-NPU HVX `kq_mask` [MEDIUM ROI]
- **Measured impact**:
  - `ATTN_PROJ_ROPE` (4K prompt): `106.5 Mcyc` (mainline) vs. **`84.1 Mcyc`** (distilled, `-22.4 Mcyc`).
  - On-NPU HVX causal `kq_mask`: Eliminates `~24 MB` of host FP16 `kq_mask` writes + `io_arena` cache flushes per 4K prompt (`0.26 ms` on HVX).
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/qwen35-attn.c`, `qwen35-step.c` (`q35_stage_build_kq_mask`).
- **Mainline portability**: **High** for on-NPU `kq_mask` in `flash-attn-ops.c`; **Medium** for matmul epilogue fusion. (Per-op VTCM `(cos, sin)` precomputation is already in mainline `rope-ops.c`.)

### 6. `Q4_1` Rescale `pipeline(disable) unroll_count(2)`, 1-Raw+2-Rescaled W8A8 Mode, & `TOK_EMBD` Tile Coalescing [MEDIUM ROI]
- **Measured impact (Waves 2-4, v81/v85)**:
  - `rescale_q4_1_wb_weight_superblock_impl` with `#pragma clang loop pipeline(disable) unroll_count(2)` eliminated all vector spills and cut `Q4_1` `FFN_DOWN` (`blk.0..3`) by **`-22.6%`** (`4.82M -> 3.73M` cycles).
  - `1 raw + 2 rescaled` (`wt_mode = 1`) in W8A8 `GDN_PROJ` saved 400 KB VTCM so `T=2048, step_cols=256` fits overlapped weight rescaling on 12 MB VTCM (`-7.7%` / `-6.41M` cycles).
  - `TOK_EMBD` LSD radix sort in L2-cached `ddr_spad_base` + unique-tile cost-balanced worker splits cut `TOK_EMBD` cycles by **`-19% to -46%`** and DDR reads by **`-68% to -73%`**.
  - Pure-HVX 3-stage `Q6_W_vdeal_VVR` 8-lane float32 broadcast replaced 8x `Q6_R_vextract_VR` in decode GDN.
- **Reference code**: `npu/hmx-ops.h`, `npu/qwen35-gdn.c`, `npu/qwen35-decode.c`, `npu/qwen35-step.c`.
- **Mainline portability**: **Very High** (each change is self-contained in `hmx-ops.h` / `matmul-hmx-w8a8.c` / `get-rows-ops.c`).

### 7. Packed 1D Contiguous GEMV DMA for `Q4_0` & `Q8_0` (Zero Weight-Layout Change) [HIGH ROI FOR DECODE]
- **Measured impact (HTP v85, 4K decode)**:
  - Cuts total AXI read bursts across decode by **`-18.8%`** (`13.45M -> 10.92M` via PMU `0x256`: `FFN_GATE_UP -22.6%`, `FFN_DOWN -23.9%`, `GDN_PROJ -28.3%`, `ATTN_PROJ_ROPE -29.2%`, `GDN_OUT -13.3%`), saving **`-0.35 to -0.45 ms/tok`** and `-10%` VTCM per tile slot.
- **How it works**: In existing tiled `Q4_0` (`576 B = 4.5` HVX vecs) and `Q8_0` (`1088 B = 8.5` HVX vecs), 2D strided DMA pads every 32-k tile to `640 B` / `1152 B` in VTCM, breaking DDR bursts every 576/1088 B. When `n_k_tiles` is even, set `aligned_tile_size = tile_size` so `dma_queue_push` takes the 1D contiguous path (`nrows = 1`), and process 2 k-tiles per loop iteration (`1152 B = 9` vecs for `Q4_0`, `2176 B = 17` vecs for `Q8_0`) using `Q6_V_valign_VVR(..., 64)` and `Q6_V_vror_VR(..., 64)` on the odd tile (0 spills).
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/hvx-ops.h` (`tiled_vec_dot_q4_0_32x1_packed`, `tiled_vec_dot_q8_0_32x1_packed`), `npu/qwen35-decode.c`.
- **Mainline portability**: **Very High** (zero repacker/GGUF changes; drops directly into `ggml/src/ggml-hexagon/htp/matmul-hvx.c` and `hvx-mm-kernels-tiled.h`).

### 8. Compact 32x256 Superblock `Q6_K` (and K-Quant) Scale Repacking [HIGH ROI FOR DECODE & RAM]
- **Measured impact (HTP v85 & v81, Qwen3.5-4B `Q4_0` with `Q6_K` tied `token_embd`/`LM_HEAD`)**:
  - Cuts `Q6_K` DDR footprint & DMA traffic by **`-6.25%`** (`896 B -> 840 B` per 32x32 tile = **`-34.8 MB`** on `LM_HEAD`, matching raw GGUF `Q6_K` byte-for-byte).
  - **v85 (12 MB VTCM)**: `LM_HEAD` `5.21 -> 4.86 ms` (`-0.35 ms/tok`), wall decode **`36.63 -> 37.23 t/s`** (`-0.44 ms/tok`).
  - **v81 (8 MB VTCM)**: wall decode **`25.61 -> 25.95 t/s`** (`-0.50 ms/tok`).
  - Also removes float scale pre-multiplication during `repack_q6_K_2d` (faster model load) and avoids fp16 rounding of `d * scale[sub]`.
- **How it works**: Store one `32 x 256` superblock (`6,720 B = 52.5` HVX vecs) as 8 sub-tiles of 6-bit weights (`8 x 768 = 6,144 B`), 4 HVX vectors of signed `int8_t` sub-scales (`512 B`, 2 sub-tiles per vector unpacked directly via `Q6_Wh_vunpack_Vb` + `Q6_Vhf_equals_Vh`), and 32 `fp16` super-scales `d` (`64 B`). Pair 2 superblocks (`13,440 B = 105` vecs) for 1D contiguous DMA in decode (0 spills on v81/v85); apply `raw_shift = tile_k_shift - 5` for W8A8 HMX rescale. The same pattern applies to `Q4_K` (`+11.1%` bloat), `Q5_K` (`+9.1%`), and `Q3_K` (`+16.4%`) in mainline `ggml-hexagon`.
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/common/qwen35-4b-config.h`, `host/repack.cpp`, `npu/hvx-ops.h`, `npu/hmx-ops.h`, `npu/qwen35-hmx.c`.
- **Mainline portability**: **Medium-High** (updates `htp-tensor.h`, `htp-repack.cpp`, `hvx-mm-kernels-tiled.h`, `hmx-mm-{f16,w8a8}-kernels.h`, and `get-rows-ops.c`; requires bumping repacked-GGUF format version if pre-repacked K-quant files are used).

### 9. Prefill Micro-Kernels: 16-Row Zig-Zag FA Softmax, Pure `Wqf32`/`Vqf16` GDN `phase3`, & Lock-Free Split W8A8 Weight Rescaling [MEDIUM-HIGH ROI FOR PREFILL]
- **Measured impact (HTP v85 12 MB VTCM & v81 8 MB VTCM, 4K `Q8_0` KV prefill)**:
  - Total prefill cycles (`OPBATCH B2+B3`): **`-34.62 Mcyc` (`-2.40%`, `1443.7 -> 1409.1 Mcyc`)** on v81 (8 MB VTCM) and **`-18.60 Mcyc` (`-1.54%`, `1206.3 -> 1187.7 Mcyc`)** on v85 (12 MB VTCM; `~30 Mcyc` unthrottled).
  - **Pure `Wqf32`/`Vqf32`/`Vqf16` GDN prefill (`hvx-ops.h`, `qwen35-gdn.c`)**: Native F16 `ssm-conv4` and in-place `silu` landed in `#34453` (`8b80239087`); keeping `l2norm128_inplace` and `gdn_hvx_phase3` in native `qf32`/`qf16` (0 spills, 0 promotions, 0 swdiv) remains open (`GDN_CONV_REC` `-4.72%` v85 / `-4.87%` v81 total with conv/silu).
  - **16-row half-tile zig-zag FlashAttention softmax (`qwen35-attn.c`, `qwen35-npu.h`)**: Processes 16 rows per half-tile (`fa_softmax_write_d_identity_half`, `fa_softmax_update_mld_half`) and removes dead `off_s_rowmax`/`off_p_rowsum` scratch (0 net extra VTCM). Cut `ATTN_FA_GATE` by **`-5.74 Mcyc` (`-4.73%`)** on v85 and **`-2.12 Mcyc` (`-1.51%`)** on v81.
  - **Lock-free contiguous tile-range split W8A8 weight rescaling (`qwen35-hmx.c`, `hmx-ops.h`)**: When `n_tot_units < 8`, `n_tot_units % 8 != 0`, or `(tail_tiles != 64 && n_col_tiles % 8 != 0)` on `Q4_0`/`Q8_0`, partitions weight tiles evenly across all 8 HVX workers into per-worker 2-slot partials in `ctx->ddr_spad_base` with a lock-free post-SPMD merge on `T0` (0 spinlocks, 0 atomics, 0 spills). Cut `FFN_DOWN` by **`-5.06 Mcyc` (`-2.89%`)** on v85 and **`-11.06 Mcyc` (`-4.65%`)** on v81, plus **`-4.12 Mcyc`** on v81 `GDN_PROJ` and **`-3.69 Mcyc`** on v81 `FFN_GATE_UP`.
- **Reference code**: `src/distilled/qwen3.5-4b/hexagon/npu/{hvx-ops.h,hmx-ops.h,qwen35-gdn.c,qwen35-attn.c,qwen35-hmx.c,qwen35-npu.h}`.
- **Mainline portability**: **High** (drops directly into `gated-delta-net-ops.c`, `flash-attn-ops.c`, and `matmul-hmx-w8a8.c` / `hmx-mm-w8a8-kernels.h`).

### 10. [EXPERIMENTAL / FORMAT-LEVEL] Signed-`m` Hybrid W4BQ (`4.25 bits/wt`, `vmpyi` Unpack + 64-Col Decode GEMV)
- **Measured impact (HTP v85)**:
  - `tg128`: `33.08 -> 35.00 t/s` (`+5.8%`); 4K decode: `31.26 -> 33.19 t/s` (`+6.2%`); 4K prompt: `+7.4%`; Weight RAM: `-30.9 MB`; Decode weight DMA: `-69.6 MB/tok` (`-5.0%`).
  - Zero-cost signed `m in [-15, 15]` (flipping nibble `7 - q = nib ^ 0x0F` when `d < 0`) drops Rel RMSE vs `Q4_0` from `5.05% -> 3.49%` while keeping exact 16-bit `Q6_Vh_vmpyi_VhVh` (0 spills).
- **Caveats**: Lossy re-quantization of `Q4_0` scales (`+277 ms` load time); better as opt-in backend-private format or offline quant than default lossless `htp-repack`.

---

## Negative Results / Do NOT Backport (Empirically Tested & Reverted)

| Idea | Measured Result | Why Skip |
| :--- | :--- | :--- |
| **4-Window Exact INT32 HMX Drain** | Superseded by 2-win half-ULP rounding (`17.78` vs `17.81` PPL) | Rounded 2-win W8A8 matches PPL, is faster, and uses half the drain VTCM |
| **Load-time precomputed 2K K-group W8A8 metadata** | Only `-10.1 Mcyc` (`~0.3%`) prefill; `+0.88-1.35s` load; `+7.3%` RAM | Runtime HVX rescale is already overlapped with HMX at `T = 2048` |
| **Crouton-native Hybrid `FFN_GATE_UP -> FFN_DOWN` 2D DMA handoff** | `+1.9 Mcyc` net regression | 576 KB strided 2D DMA crouton writeback causes DRAM row-buffer misses |
| **FP16 fast sigmoid in `T = 1` decode `FFN_GATE_UP` SwiGLU** | Decode outlier overflow/corruption | Keep `T = 1` decode SwiGLU in FP32 (decode is GEMV bandwidth-bound) |
| **32-col `FFN_DOWN` W8A8 tiling** | `+48.5 Mcyc` regression on v81 | Doubles HMX submits (`40 -> 80`) and forces 64B strided residual DMA |
| **1D `q8_64` intermediate between `FFN_GATE_UP` and `FFN_DOWN`** | `+117.8 Mcyc` regression in `FFN_GATE_UP` | Extra `int8` quant pushes HVX past HMX+DMA shadow; keep writeback FP16 |
| **Single-rescaled compact `FFN_DOWN` on `Q4_0`** | `+0.20 Mcyc/layer` regression on `Q4_0` (`blk.4..31`) | Serializes rescale behind HMX; enable only for `Q6_K`/`Q8_0` (`step_src_bytes >= 400 KB`) |
| **Full W8A8 INT8 FlashAttention (`QK^T` + `PV` + FP32 `O`)** | `+88.0 Mcyc` regression | `+12.2M` HVX pkts/layer for INT32 decode/P-quant/FP32 O; FP16 FA overhaul won `-51.3 Mcyc` |
| **16-row half-blocking in `FFN_GATE_UP` SwiGLU worker** | `+1.9 Mcyc` regression | Halving L1D stack doubled `eval_2g_tile_*` call overhead; keep 32-row blocks |
| **FA softmax `rb_l1` buffers in `ddr_spad_base`** | `+2.5 Mcyc` FA Slice 1 regression | Softmax row buffers thrash DDR; keep stack `rb_l1[4][4]` for `Bc <= 256` and VTCM `vtcm_row_bufs` for `Bc > 256` |
| **`pipeline(disable)` on hot HVX SwiGLU loop** | `+72 Mcyc` (+45% `FFN_GATE_UP`) regression | Hiding 1 `v-readonly` reload by disabling software pipelining destroys HVX IPC; keep `unroll(disable)` only |
| **4-head batching in `q35_gdn_out_w8a8_norm128_inplace`** | `+4.9M` to `+6.0M` `GDN_OUT` regression | Halving 8-head batching serializes `rsqrt_f32` and adds HVX packets to hide harmless `v-readonly` reloads |
| **Scalar radix sort directly on VTCM (`TOK_EMBD`)** | `+1.22 Mcyc` regression despite `-68%` DDR reads | VTCM is uncached for scalar loads/stores; stage token IDs + radix sort in L2-cached `ddr_spad_base` |
| **1-head-at-a-time decode FA QK dot (`q35_dec_fa_qk_dot32_1h_f16`)** | `+111 Kcyc` (+24% vs 2-head) regression | Re-reading 16 KB K twice from VTCM doubles K load bandwidth; keep 2-head 2-K-rows-at-a-time (0 spills) |
| **Interleaved DDR tile streams (`ct_step = 8`) & `n_pf = 16` on `LM_HEAD`** | `0` GB/s gain (`107.4-107.5 GB/s` unchanged); `+40 us` from 2D strided logit writeback; 64B FP16 VTCM store collision | LPDDR5X controller already saturates at `n_pf = 8` with contiguous per-worker ranges; keep per-worker tile boundaries 128B-aligned (even tile counts for FP16) |
| **Per-token zero-weight branch in decode FA PV/V-dequant** | `+361 us/tok` `ATTN_FA_GATE` regression | Branch inside `j = 0..cur_bs` breaks HVX software pipelining and adds 4 in-loop vector spills; keep branchless loops |
| **`Q6_Vh_vsplat_R` + `vmux` replacing `hvx_vec_repl_2x_f16` in V-dequant** | `+72 us/tok` `ATTN_FA_GATE` regression | Needs 2 `vsplat` + 1 `vmux` (3 ops + 2 scalar loads) per pair vs 1 `vdelta` + 1 `vror` (2 ops); `vsplat` only wins for 1-scale-per-vector broadcast (PV accum) |
| **`hvx_vec_fast_silu_qf16` in `FFN_GATE_UP` SwiGLU loop** | `+29.3 Mcyc` v85, `+33 Mcyc` v81 regression | Keeping `g` and `e` live simultaneously adds 1 vector spill inside the SW-pipelined SwiGLU loop; keep `hvx_vec_fast_sigmoid_f16` |
| **Fused `q35_ffn_w8a8_eval_2g_blk_f16` quad loop** | `+17.5 Mcyc` v85, `+29.4 Mcyc` v81 regression | Despite cutting packets `130 -> 59`, fusing two short loops into a 59-packet loop prevents LLVM software pipelining |
| **`GDN_OUT` in-place contiguous 1D residual DMA (`vtcm_res`)** | `+3.0 Mcyc` v85, `+1.8 Mcyc` v81 regression | Extra chunk split doubles `w_out` DMA + rescale and leaves a 5 MB write unoverlapped |
| **Split W8A8 weight rescaling on `Q6_K`** | `+7.8 Mcyc` v81 `FFN_DOWN` regression | Repeated 8-tile superblock scale scans cost more than unit imbalance; keep split rescaling restricted to `Q4_0`/`Q8_0` |
| **Spinlock merge across Hexagon SPMD workers** | DSP deadlock / watchdog timeout | Never spinlock across HVX SPMD workers; use lock-free per-worker partial slots in `ctx->ddr_spad_base` + post-SPMD merge on `T0` |

---

## Already Landed in Mainline (`6790357d4f`)

| Item | Landed Commit(s) / Location | Notes |
| :--- | :--- | :--- |
| Fused L2Norm (`RMS_NORM+SCALE`) into staged `SSM_CONV` epilogue pipeline | `8612d68197` (`#34506`: `htp-fusion.cpp`, `ssm-conv.c`) | Eliminates standalone Q/K `RMS_NORM+SCALE` ops after `SSM_CONV`; 8-thread strided multi-NPU `conv1d` remains open |
| Fused `RMS_NORM_MUL_GLU` into HMX/HVX `MUL_MAT` (`GDN_OUT`) | `65c49a2e29` (`#34467`: `htp-fusion.cpp`, `matmul-hmx-*.c`) | Eliminates intermediate DDR roundtrip between `RMS_NORM_MUL_GLU` and consumer `MUL_MAT` |
| Native F16 `ssm-conv4`, in-place F16 `silu`, & paired F32 sigglu sigmoid | `8b80239087` (`#34453`: `glu-ops.c`, `ssm-conv.c`) | Backported fast F16 conv/silu and paired sigmoid micro-kernels |
| Standalone `SSM_CONV` `n_t` tiling + `dma_pipe_io_run` | `4a31d3ebe5` (`#34144`: `ssm-conv.c`) | Improves standalone `SSM_CONV`; 8-thread strided conv remains open |
| Per-op VTCM `(cos, sin)` precomputation in `ROPE` | `rope-ops.c` (`rope_cs_precomp_task`, `rope_task_precomp`) | Precomputes `(cos, sin)` table in VTCM per `ROPE` op |
| GDN prefill overhaul: 100% `vscatter` removal (`phase6` 5-stage `vshuff` + `vtcm_m` elimination), 2-group HMX/HVX ping-pong + odd-stride VTCM bank padding (`hmx_group_pad`), Wave 4 HVX micro-kernels + batched HMX dispatch, and dual-HVX-per-head recurrence (`dual_hvx` + `separate_aliases`) | `7258196bf3` (`#33831`: `gated-delta-net-ops.c`, `gated-delta-net-ops.h`) | Landed GDN prefill overhaul items 1, 2, 3, and 5; `ssm-conv.c` L2Norm/strided conv remains open |
| 8-head batched `RMSNorm_128` + `HTP_OP_RMS_NORM_MUL_GLU` fusion | `7258196bf3` (`#33831`: `glu-ops.c`, `hvx-glu.h`, `htp-ops.h`) | Standalone fused norm+gate op landed; fusing into consumer `GDN_OUT` `MUL_MAT` remains open |
| Double-buffered W8A8 weight DMA | `matmul-hmx-w8a8.c` | Overlaps weight DMA with HVX rescale and HMX compute |
| Dynamic `(m_chunk, n_chunk)` VTCM solver | `matmul-ops.h` | Dynamically sizes output-column chunks to fit available VTCM |
| Per-NPU `profile-op` logging (`GGML_HEXAGON_PROFILE=1,2`) | `ggml-hexagon.cpp` | Reports per-rank `HTP0..HTPn` op profiling for multi-NPU balance analysis |
| Prefill FP16 FlashAttention overhaul: strip-chunked mask scan, `Br/Bc <= 256`, tile `cmask` skipping, 4-row-quad L1D softmax, fused `Q8_0` KV, deep HMX, fused O-norm, `vextract` & `swdiv` removal | `fb8774a79f` (`#33741`: `flash-attn-ops.c`, `hmx-fa-fp16-kernels.h`, `hmx-fa-w8a8-kernels.h`) | Eliminated `Q6_R_vextract_VR` from FA compute loops (`38 -> 7`) and software divisions; lessons also applied back to distilled |
| W8A8 signed-`m` rescale (`hmx_qf32_to_i32_zp128` + `xor 0x80`), 32x64 L1D GLU staging with direct `Wqf32 -> Vhf` pack, SW-pipelined 1-vec FP16 GLU strips, and `ddr_spad_base` worker scratch | `bd9a15f6ad` (`#33581`: `hmx-w8a8-utils.h`, `hmx-mm-w8a8-kernels.h`, `matmul-ops.c`) | Replaces `hvx_vec_i32_from_qf32_rnd` across W8A8 matmul/FA; `ddr_spad_base` worker scratch pattern also applied back to distilled |
| Fused `MUL_MAT_NX + GLU` (SwiGLU/GeGLU) + 4-buf HMX + 0-spill `loop0` FP16 GLU + trimmed sub-ULP FP16 sigmoid pair + deferred DMA pop + pre-issued chunk-0 weight DMA | `3e05d4d915` (`htp-fusion.cpp`, `matmul-ops.c`, `hvx-sigmoid.h`) | Cut Qwen3.5-4B `FFN_GATE_UP` to `203 ms` (`414 Mcyc`) |
| Fused `RMS_NORM_MUL + MUL_MAT[_ADD/_NX/_NX_GLU]` | `htp-fusion.cpp` (`HTP_FUSE_RMS_NORM_MUL_MM`), `matmul-hmx-{w8a8,f16}.c` (`norm_w_idx`) | Eliminates standalone `RMS_NORM_MUL` DDR roundtrip |
| 32-tile (64 KB) capped single-packet 64-col `weight.b:deep` + `mxswapacc` + `:cm` activation layout | `642d644a28` (`hmx-utils.h`, `hmx-mm-w8a8-kernels.h`) | Cut `GDN_PROJ` `MUL_MAT_NX` by `-35%` |
| W8A8 `MUL_MAT + ADD` 1-step-ahead FIFO 2D bypass DMA | `c31859733` (`matmul-hmx-w8a8.c`) | Double-buffered 2D bypass residual DMA |
| 4-K-grouped (`wb`) `Q4_0`, `Q4_1`, `Q8_0` weight repacking | `c31859733`, `642d644a28` (`htp-repack.cpp`, `hmx-mm-w8a8-kernels.h`, `hvx-mm-kernels-tiled.h`) | Zero weight `vshuff` in rescale & decode dot |
| 2-window W8A8 half-ULP rounding (`emit_int_hmx_scales_and_bias`), hybrid mode dropped | `ca123ba763`, `c2d2fc6a10` (`hmx-w8a8-utils.h`) | Supersedes 4-window INT32 drain (matches FP16 HMX PPL with half the drain VTCM) |
| v81+ `hvx_vec_exp2_neg_f16` in GDN & FlashAttention | `393ed9c103`, `f03e7f60c9` (`gated-delta-net-ops.c`, `flash-attn-ops.c`) | Faster FP16 exp2 in GDN `phase1b` & FA softmax |
| Single-NPU split-KV decode FlashAttention (`T_q = 1`, `n_kv < n_hvx`) | `flash-attn-ops.c` (`flash_attn_ext_f16_split_kv_thread` + `flash_attn_ext_f16_split_merge_thread`) | Splits KV blocks across HVX workers + online-softmax merge |
| `ssm-conv` token-major `Conv1D + SiLU -> F16` (`965 us/layer` at 2K) | `32d092d81`, `0fa33f9f29` (`ssm-conv.c`) | `L2Norm_128` fusion and 8-thread strided conv still open |
| GDN 8-buffer VTCM scratch elimination (`-652 KB`) | `92dd0a685` (`gated-delta-net-ops.c`) | Crouton unpack/pack fused into phases |
| Lock-free 2-cacheline `work-queue.c` + `HAP_set_ddr_perf_mode` + `dspqueue_read_noblock` + `OPPOLL=50` | `c9732fefb`, `main.c` (`L617`, `L788`) | Also ported to distilled |

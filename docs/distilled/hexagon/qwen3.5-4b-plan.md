# Qwen3.5-4B Hexagon HTP Distilled Optimization Plan

Consolidated roadmap and engineering log for `src/distilled/qwen3.5-4b/hexagon/` (32 hybrid layers: 24 Gated DeltaNet + 8 Full-Attention, `D = 2560`, `FF = 9216`, `16 Q / 4 KV` GQA=4 `d_head = 256`, `16 K / 32 V` GDN `d_head = 128`, tied `token_embd`, `mdev` row-split `N_NPU = 1, 2, 4`).

Related docs:
- [Architecture & Build Guide](qwen3.5-4b.md)
- [Mainline Backport Ideas & Negative Results](qwen3.5-4b-backport-ideas.md)

---

## 1. Target Hardware Tiers & Design Rules

- **Minimum VTCM target**: **8 MB VTCM** (`< 8 MB` devices are out of scope).
- **Primary validation tiers**:
  - **Snapdragon v81 (8 MB VTCM)**
  - **Snapdragon v85 (12 MB VTCM)**
  - **Quad-v81 `mdev` (16 MB VTCM/NPU, `n_npu = 4`)**: preserve all `q35_mdev_partition`, `q35_npu_barrier`, `w2`/`w4` conv split workers, head-split GDN recurrence, zig-zag FA Q-slice balancing, and decode `AllGather` paths.
- **Strictly lossless**: All active optimizations preserve exact accuracy and greedy output parity with mainline `ggml-hexagon`. Lossy/approximate ideas are deferred to Section 6.
- **Strict isolation**: Zero `#include`s or link dependencies on `ggml/src/ggml-hexagon/` or `ggml-base`.
- **Hexagon HTP coding rules**:
  1. Zero scalar reads/writes on VTCM; use DMA or 128B HVX / 32x32 HMX instructions.
  2. Zero scalar math, float promotions (`--promotions`), or in-loop software divisions (`--swdiv`).
  3. Strict FIFO multi-buffered DMA pipelines (`src_bypass = 1, dst_bypass = 1`).
  4. Zero in-loop vector register spills (`ggml-hexagon-inspect.py --spills --strict`) and zero `Q6_R_vextract_VR` in hot loops.
  5. Keep `HTP_TRACE_EVT_*` hooks intact and multiline macros aligned (`ggml-hexagon-align-macros.py`).

---

## 2. Completed Foundation (Phases 1-4 + Session/Specialization Polish)

- **Phase 1-2 (DMA Pipeline, Native Layouts, Multi-Slab Loader)**: Pure DMA mem-ops, head-major KV cache (`f16` and planar `q8_0`), worker-grouped `wqkv`/`ssm_conv1d`/`conv_state`, `<= 1 GiB` multi-slab weight loader, `Q35_MAX_UBATCH = 2048`, dedicated `scratch_arena`, bounded `dspqueue` cache ops.
- **Phase 3 (Crouton & W8A8 INT HMX Prefill)**: W8A8 INT HMX (`KGROUP = 2048`) across FFN, GDN, and Full-Attention; fused `attn_norm`/`post_attn_norm` + U8 SM pack; fused `Q/K_norm + RoPE_neox_64`; fused `GDN_OUT` `RMSNorm_128 + SwiGLU + ssm_out + ADD`; chunked HMX GDN prefill (2-group ping-pong, `dual_hvx`, `vscatter`-free `phase6`, FP16 `ssm_state`); on-NPU HVX `kq_mask`.
- **Phase 4 (Persistent-VTCM Single-Dispatch Decode `T <= 4`)**: Single `work_queue_run` across all 32 layers + `output_norm` + `lm_head`, 0 `scratch_arena` DDR traffic on `T = 1`, 2-Q-head QK + 4-Q-head dealt PV decode FA, planar `q8_0` KV support.
- **Early Session Init, Hot-Worker Specialization & `mdev` (`n_npu = 1, 2, 4`)**: Split host `open()`/`start(session_cfg)`, one-time FD mapping + weight directory DMA + worker pointer binding at `_start`, compact per-step `dspqueue` request, row-split prefill + `AllGather` decode + zig-zag causal FA balancing.

---

## 3. Follow-Up Profiling Diagnosis (Post-Mainline `#33581`, `#33741`, `#33831`, `#34144`, `#34257`)

After mainline `ggml-hexagon` absorbed W8A8 GLU, FlashAttention optimizations, and chunked HMX GDN, prefill cycle margins on v85 (12 MB VTCM) narrowed to 7-8% (`716.2M` vs `770.7M` cycles on `pp2048`; `1465.9M` vs `1594.1M` cycles on 4K prefill), while decode retained a 7-10.6% lead (`73.85M` vs `82.59M` cycles/tok at `d4096`).

Stage-by-stage bottlenecks identified on v85 (`PROFILE=2`, `T=2048` / `T=1928`):
1. **FlashAttention (`ATTN_FA_GATE`)**: Artificial `Br <= 256, Bc <= 256` cap (`uint8_t tile_mask`) uses only `5.41 MB` of `12.53 MB` VTCM (`8` KV blocks vs mainline's `Br=256, Bc=640`, `10.94 MB`, `4` KV blocks) -> `+23%` slower per call at `T=2048` (`7.96M` vs `6.46M/call`).
2. **FFN (`FFN_GATE_UP` + `FFN_DOWN`)**:
   - `FFN_DOWN` (`cols=64`) dispatches `10` rescale jobs (`2` col tiles x `5` groups) across `8` HVX workers (`62.5%` util), hitting `Q4_1` `blk.0..3` (`4.83M` vs `3.98M` mainline), and 4 residual buffers force `r64=15` (3 passes: `960+960+128`) on 12 MB VTCM.
   - `FFN_GATE_UP` allocates separate gate/up weight buffers (2x weight VTCM vs mainline's shared 2 raw + 2 rescaled buffers).
3. **GDN (`GDN_CONV_REC` + `GDN_OUT`)**:
   - `q35_gdn_pre_core_prefill_worker` does unpipelined scalar gate DMAs, 3 separate VTCM passes (`conv4` -> `silu` -> `l2norm` with `Q6_R_vextract_VR`), and strided 2D writes (`512B/1024B` across `4KB/8KB`) re-read via strided `256B` 2D DMAs in `q35_stage_gdn_conv_rec`.
   - `q35_gdn_out_w8a8_norm128_inplace` has 5 in-loop vector spills; `q35_gdn_w8a8_run_out_chunk` uses 4 residual buffers instead of 2 in-place buffers.
4. **Decode & Misc**:
   - `q35_dec_fa_qk_dot32_2h_f16` has 28 in-loop vector spills (`[V-ROUNDTRIP!]`).
   - `q35_dec_gdn_add_scaled_dot8_f16` has 8 back-to-back `Q6_R_vextract_VR` stalls.
   - `q35_tok_embd_prefill_worker` overfetches 32-row `Q6_K` tiles (`3.75M` vs `0.84M` mainline).

---

## 4. Completed Lossless Follow-Up Waves (Waves 1-4)

All four lossless waves have landed and been verified on both v85 (12 MB VTCM) and v81 (8 MB VTCM), preserving `mdev` (`n_npu = 1, 2, 4`, 16 MB VTCM/NPU) and `0` `[V-ROUNDTRIP!]` spills, `0` float promotions, and `0` in-loop software divides across both `v81` and `v85` binaries.

### Wave 1: Uncap FlashAttention Prefill (`Bc <= 1024`, `uint32_t tile_mask`) [DONE]
- Uncapped `fa_select_tiling` (`npu/qwen35-attn.c`) from `Br/Bc <= 256` to `Br/Bc <= 1024`, upgraded `tile_mask` to `uint32_t`, generalized `cmask` paths to 32 col tiles, kept stack `rb_l1[4][4]` for `Bc <= 256` and zero-wait VTCM `factx->vtcm_row_bufs` for `Bc > 256`, parallelized `fa_scan_active_blocks` across `n_hvx` workers, overlapped async O writeback DMA with next-head Q/K/V/M prefetch, and eliminated spills in `q35_attn_norm256_rope64_blk_inplace` (8 -> 2 `v-readonly`) and `q35_attn_fp16_sigglu_pack_row_pair` (16 -> 0).
- **Measured (`PROFILE=2`, `T=2048` / `T=1928`)**:
  - v85 (12 MB VTCM): `ATTN_FA_GATE` Slice 0 `7.96M -> 6.59M/call` (`-17.2%`, `28.2 -> 20.5 ms`); Slice 1 `15.97M -> 15.60M/call` (`65.6 -> 56.3 ms`, beating mainline `17.24M/call` by `-10.8%`).
  - v81 (8 MB VTCM): `ATTN_FA_GATE` Slice 0 `8.25M -> 7.16M/call` (`-13.3%`, `37.9 -> 23.7 ms`); Slice 1 `86.5 -> 64.3 ms`.

### Wave 2: FFN Prefill Tiling, Balanced Chunking, & `Q4_1` Rescale [DONE]
- Fixed `FFN_GATE_UP` `dual_wt` selection (`npu/qwen35-ffn.c`) to evaluate `can_dual` at balanced `r_bal = ceil(r64_total / n_chunks)` and added 2-rescaled-buffer fallback (`sc=256` Regime 1 fits 12 MB `T=512` in 11.82 MB).
- Converted `FFN_DOWN` to 2 in-place `vtcm_res_buf[2]`, added dynamic `down_cols in {128, 64}` (`20` rescale jobs = `83%` HVX util), balanced `r64_down` chunking, `mode = 1` (`2 raw + 1 rescaled`) with dynamic `sc_slot`, extracted spill-free `q35_ffn_w8a8_add_pack_quad_f16_strided` (0 spills), and set `#pragma clang loop pipeline(disable) unroll_count(2)` in `rescale_q4_1_wb_weight_superblock_impl` (`npu/hmx-ops.h`, 0 spills).
- **Measured (`PROFILE=2`, `T=2048` / `T=1928`)**:
  - v85 (12 MB VTCM): `FFN_DOWN` Slice 0 `113.22M -> 100.91M` (`-10.9%`, beating mainline `108.94M`; `Q4_1` `blk.0..3`: `-22.6%`), Slice 1 `109.09M -> 96.11M` (`-11.9%`); `FFN_GATE_UP` Slice 1 `165.58M -> 159.67M` (`-3.6%`).
  - v81 (8 MB VTCM): `FFN_GATE_UP` Slice 0 `344.90M -> 187.19M` (`-45.7%`, `-157.7M` cycles), Slice 1 `345.45M -> 192.63M` (`-44.2%`); `FFN_DOWN` Slice 0 `158.33M -> 138.30M` (`-12.7%`).

### Wave 3: GDN Prefill Overhaul - Contiguous Native Layouts, Pipelined `pre_core`, & `GDN_PROJ`/`GDN_OUT` [DONE]
- Unified disjoint `buf_a` layout (`wqkv` at `buf_a`, `v_out` at `buf_a + T * 16384`, `gdn_out` reusing `buf_a`) across `n_npu = 1, 2, 4` (`npu/qwen35-step.c`, `npu/qwen35-npu.h`, `npu/qwen35-gdn.c`).
- Switched `wqkv` to worker-major `[8][T][1024]` and `q_norm`/`k_norm`/`v_out` to head-major `[16/32][T][128]` across `GDN_PROJ`, all 4 conv workers (`pre_core`, `conv_range`, `split_w2`, `split_w4`), and `gdn_dma_push_chunk_inputs` (flat 1D 16 KB bursts instead of 256 B 2D DMAs).
- Pipelined scalar gate DMAs in `q35_gdn_pre_core_prefill_worker`, replaced `Q6_R_vextract_VR` in `hvx_gdn_l2norm128_inplace_f16` with pure HVX broadcasts, added `wt_mode = 1` (`1 raw + 2 rescaled`) in `GDN_PROJ` so `T=2048` fits `step_cols=256` with overlapped rescaling on 12 MB VTCM, and converted `GDN_OUT` to 2 in-place `vtcm_res_buf[2]` with dynamic `out_cols in {128, 64}` (1 weight pass on 8 MB VTCM).
- **Measured (`PROFILE=2`, `T=2048` / `T=1928`)**:
  - v85 (12 MB VTCM): `GDN_PROJ` Slice 0 `83.57M -> 77.16M` (`-7.7%`); `GDN_CONV_REC` Slice 0 `167.38M -> 160.92M` (`-3.9%`), Slice 1 `161.70M -> 156.27M` (`-3.4%`).
  - v81 (8 MB VTCM): `GDN_CONV_REC` Slice 0 `170.94M -> 164.64M` (`-3.7%`), Slice 1 `165.37M -> 158.48M` (`-4.2%`); `GDN_PROJ` Slice 0 `106.58M -> 102.17M` (`-4.1%`); `GDN_OUT` AXI reads (`pmu[5]`) `-13%` (`7.57M -> 6.59M`).

### Wave 4: Decode (`T=1`) Spill/Vextract Cleanup & `TOK_EMBD` Tile Coalescing [DONE]
- Eliminated all 28 `[V-ROUNDTRIP!]` in-loop vector spills in `q35_dec_fa_qk_dot32_2h_f16` (`npu/qwen35-decode.c`) by processing 2 K rows at a time without hoisting `vq0/vq1[0..3]` across `j` (`28 -> 0` spills).
- Replaced 8x `Q6_R_vextract_VR` in `q35_dec_gdn_add_scaled_dot8_f16` with 3-stage pure-HVX `Q6_W_vdeal_VVR` broadcasts and replaced per-head `vextract` of `vtcm_gate`/`vtcm_beta` with direct loads.
- Optimized `q35_stage_tok_embd` / `q35_tok_embd_prefill_worker` (`npu/qwen35-step.c`) with LSD radix sort in L2-cached `ctx->ddr_spad_base`, weighted unique-tile cost-balanced worker splits, once-per-tile DMA coalescing, and cached duplicate-token row reuse (preserving `mdev` per-rank `(t0, t_local)` partitioning).
- **Measured (`PROFILE=2`, 4K prompt + 127 decode)**:
  - v85 (12 MB VTCM): decode `ATTN_FA_GATE` `507.6K -> 459.6K` (`-9.4%`, `220.3 -> 199.5 us`); decode `GDN_CONV_REC` `-1.5%`; prefill `TOK_EMBD` `-19.4%` (Slice 0) / `-32.9%` (Slice 1) with `-68%` to `-73%` DDR reads (`pmu[5]`).
  - v81 (8 MB VTCM): prefill `TOK_EMBD` `-33.8%` (Slice 0) / `-46.0%` (Slice 1); decode `GDN_CONV_REC` `-1.9%`.

### Final Verified Back-to-Back A/B `llama-bench` (`-p 512,2048,4096 -n 128 -d 0,4096 -b 2048 -ub 2048 -fa 1 -ngl 99 -t 6 -r 3 --hex-oppoll=1`)

| Test | v85 Mainline (12 MB) | v85 Distilled (12 MB) | v85 Gain | v81 Mainline (8 MB) | v81 Distilled (8 MB) | v81 Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pp512` | `5015.2 t/s` | **`5907.5 t/s`** | **`+17.8%`** | `3294.4 t/s` | **`4012.3 t/s`** | **`+21.8%`** |
| `pp2048` | `4795.8 t/s` | **`5824.9 t/s`** | **`+21.5%`** | `3448.8 t/s` | **`4436.6 t/s`** | **`+28.6%`** |
| `pp4096` | `4292.7 t/s` | **`5147.3 t/s`** | **`+19.9%`** | `3097.2 t/s` | **`3861.0 t/s`** | **`+24.7%`** |
| `tg128` (`d=0`) | `30.25 t/s` | **`32.54 t/s`** | **`+7.6%`** | `22.96 t/s` | **`24.85 t/s`** | **`+8.2%`** |
| `pp512 @ d4096` | `3611.2 t/s` | **`4265.7 t/s`** | **`+18.1%`** | `2569.8 t/s` | **`3169.5 t/s`** | **`+23.3%`** |
| `pp2048 @ d4096` | `3538.4 t/s` | **`4225.0 t/s`** | **`+19.4%`** | `2496.1 t/s` | **`3073.9 t/s`** | **`+23.2%`** |
| `pp4096 @ d4096` | `3375.1 t/s` | **`4000.1 t/s`** | **`+18.5%`** | `2363.7 t/s` | **`2841.8 t/s`** | **`+20.2%`** |
| `tg128 @ d4096` | `28.53 t/s` | **`31.04 t/s`** | **`+8.8%`** | `21.66 t/s` | **`23.51 t/s`** | **`+8.5%`** |

*(Clean real-prompt `sample_prompt_4096.txt` (`3976` tok + `128` gen, greedy): v85 `5382.3` vs `4740.1 t/s` prompt [`+13.5%`, `6072.6 t/s` cool] and `30.99` vs `27.69 t/s` gen [`+11.9%`]; v81 `3939.8` vs `3701.5 t/s` prompt [`4914.1 t/s` cool] and `23.49` vs `21.38 t/s` gen [`+9.9%`].)*

---

## 5. Verification Commands

```sh
# Build Release (v81 + v85) and push
python3 scripts/snapdragon/build.py --target adb:<serial> --distilled --distilled-only --push

# Binary inspection (0 in-loop spills, 0 promotions, 0 swdiv)
python3 scripts/snapdragon/ggml-hexagon-inspect.py --lib pkg-adb/llama.cpp/lib/libdistilled-qwen35-htp-v85.so --spills --promotions --swdiv
python3 scripts/snapdragon/ggml-hexagon-inspect.py --lib pkg-adb/llama.cpp/lib/libdistilled-qwen35-htp-v81.so --spills --promotions --swdiv

# A/B llama-bench (--distilled 0 vs 1)
python3 scripts/snapdragon/run.py --target adb:<serial> --hex-oppoll=1 --distilled <0|1> -- \
  ./bin/llama-bench -m ../gguf/Qwen3.5-4B-Q4_0.gguf -p 512,2048,4096 -n 128 -d 0,4096 -b 2048 -ub 2048 -fa 1 -ngl 99 -t 6 -r 3

# Stage-by-stage PROFILE=2 & greedy parity (--temp 0 --seed 42)
python3 scripts/snapdragon/run.py --target adb:<serial> --hex-oppoll=1 --hex-profile=2 --distilled <0|1> -- \
  ./bin/llama-completion -m ../gguf/Qwen3.5-4B-Q4_0.gguf -f ../sample_prompt_4096.txt \
  --device HTP0 -c 32768 -ngl 99 --jinja -st -n 128 -fa on -b 2048 -ub 2048 -t 6 --temp 0 --seed 42
```

---

## 6. Deferred / Long-Term Backlog (Lossy / Format-Level)

Deferred far down the pipeline until all lossless opportunities are exhausted:
- **Two-Stage / Clustered IVF `lm_head` Pruning** (248K vocab `Q6_K` = `521 MB`, `5.2 ms/tok` DMA-bound on decode).
- **Low-Rank SVD-64 Coarse `lm_head` Filter** or **Static Frequency + Prompt Shortlist**.
- **Lossy Signed-`m` Hybrid W4BQ (`4.25 bits/wt`)** (see [backport log](qwen3.5-4b-backport-ideas.md)).

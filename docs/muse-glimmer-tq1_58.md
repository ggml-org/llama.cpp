# Muse Glimmer 1.5 FFN 1.58-bit branch

Branch: muse-glimmer-ffn-1.58bit (forked from llama.cpp 80d05b1).

This branch adds a dedicated ternary type for the Muse Glimmer 1.5 GGUF files whose
language-model FFN weights were quantized to {-1, 0, +1} and packed as base-3:

- GGML type: GGML_TYPE_TQ1_58 = 144 (tq1_58)
- block size: 256 weights, 53 bytes per block
- block layout: qs[51] little-endian base-3 integer (value = sum(code[i] * 3^i),
  code = 0,1,2 -> -1,0,+1) followed by a fp16 scale
- tensor shape: logical [K, N] (same as the other LLM weight tensors)
- payload: 1.59375 bits/weight for trits, 1.65625 bits/weight including the fp16 scale
- KV cache type: GGML_TYPE_FP4 = 145 (fp4), E2M1 values with a FP16 scale per 64-value block, 34 bytes per block (4.25 bits/weight)

## Implemented backends

- CPU: dequantize_row_tq1_58, quantize_row_tq1_58_ref, and a shared TQ1_0
  row-shadow cache. Each TQ1_58 row is converted once to TQ1_0 (54-byte blocks)
  and then evaluated with the standard AVX2/AVX-512 TQ1_0 q8_K vec_dot. The
  cache is shared across threads, lock-free on hits, keyed by row pointer plus
  a three-block signature, and uses about 4.4 GB extra RAM for the pure model.
  CPU buffer free/set/clear/copy operations invalidate matching entries through
  a backend callback, so row shadows are released when models or buffers are
  freed. CPU text-only generation measured 3.44 tok/s on 32 threads in the
  latest run, up from 2.98 tok/s for the previous release (3.57 tok/s in the
  original QAT v2 check). The original
  ggml_vec_dot_tq1_58_q8_0 LUT path remains available for direct q8_0 callers.
- CUDA/HIP (shared ggml-cuda sources): dequantize_tq1_58 for the
  conversion/cuBLAS path, vec_dot_tq1_58_q8_1, and lazy device-side shadows.
  On RDNA3.5/RDNA4_M, MMQ, fused gate/up MMQ, and single-token decode all use
  one 58-byte base-81 shadow per tensor (64 seven-bit codes + fp16 scale).
  Other architectures keep the 66-byte TQ2_0 shadow for TQ1_58 MMQ and decode.
  The GGUF file itself remains TQ1_58.
- RDNA3.5/RDNA4_M shadow memory: before this pass the pure model allocated a
  per-tensor TQ2_0 MMQ shadow (~5.34 GB), a paired base-81 gate/up decode
  shadow (~3.13 GB), and a single base-81 down shadow (~1.57 GB), about 10.0 GB
  total. Sharing the per-tensor base-81 shadow across MMQ and decode removes
  the TQ2_0 and paired shadows, leaving about 4.70 GB (saving about 5.3 GB for
  the pure model; the hybrid gate/up weights drop from about 6.7 GB to 3.1 GB).
  The B81 MMQ loader reads one 32-bit window per thread for its four codes and
  uses a global L1-cached LUT instead of divergent constant-memory lookups.
- RDNA3.5 MMQ: added TQ1_0 and TQ2_0 MMQ tile configs for gfx1150-gfx1153 and
  RDNA4_M, and routes TQ1_58 and TQ1_0 through the base-81 MMQ path for prompt
  processing (other architectures keep the TQ2_0 MMQ path).
  This avoids expanding the FFN weights to F16 for hipBLAS. The WMMA path keeps
  I = 16 * nwarps (64 rows for 128 threads, 128 rows for 256 threads); the
  TQ2_0 J=16/32/64/128 configs and the Q4_1 J=48..128 configs use the
  128-thread/I=64 tile after measurement.
- RDNA3.5 MMQ Stream-K: the fallback-free TQ2_0 and Q4_1 J=16..128 configs use
  Stream-K and an occupancy target of 3. RDNA3.5 is included in the multi-block
  CU path so Stream-K launches nsm * occupancy blocks (120 on gfx1151) instead
  of one block per CU. This balances the smaller attention and FFN-down tiles
  across the CUs while keeping the fused FFN gate/up tiles on the tiled path.
- RDNA3.5 MMVQ: single-token Q4_1 uses VDR=4 and two output rows per block;
  paired dot-product helpers share activation loads across the two rows.
  TQ1_0 keeps two rows per block, while the TQ2_0 shadow uses one row on this
  part after measurement (two-row TQ2_0 helpers are available for other archs).
  On RDNA3.5 and RDNA4_M, TQ1_0 FFN weights use the shared base-81 shadow for
  MMQ prompt processing, the fused gate/up/GLU path, and the dedicated
  single-token gate/up and single-output kernels, so upstream-style TQ1_0
  models get the same fast paths. Other architectures keep the native TQ1_0
  kernels.
- RDNA3.5 single-token Q4_1 single-output MMVQ: a dedicated kernel
  (mul_mat_vec_q_q4_1_1out) handles the O projection, LM head, and the
  last-layer attention gate with one warp per output row, mirroring the
  paired Q/gate kernel. The generic two-row helper remains in use for other
  Q4_1 paths and batch sizes.
- K/V projection fusion: the Muse Glimmer graph expands the raw Q/K/V
  projections before their norms, RoPE, and KV-cache rotation, and the Q4_1
  pair fusion skips the view/reshape nodes between them. K and V then share one
  paired MMVQ launch with one activation quantization per layer. Greedy text
  output matches the unfused path.
- Compact base-81 shadow: single-token MMVQ and (on RDNA3.5/RDNA4_M) MMQ read
  the same 58-byte shadow block (56 bytes of 64 seven-bit base-81 codes plus
  the FP16 scale). Each lane decodes eight codes with a shared 81-entry LUT and
  dp4a; the gate/up kernel reads the separate per-tensor gate and up shadows
  with one q8_1 load, so no interleaved pair shadow is needed. The two 32-bit
  load helper replaces the previous seven-byte loop. Greedy 16-token output
  matched the TQ2_0 build, and test-backend-ops passed 13/13 TQ1_58 and 16/16
  TQ1_0 MUL_MAT cases.
- Attention Q/gate fusion: the Muse Glimmer graph places the gate projection
  next to Q for all layers except the last, and a dedicated RDNA3.5 MMVQ kernel
  computes both Q4_1 projections in one launch with one q8_1 activation load.
  The text outputs match the unfused path. Because Q4_1 is already bandwidth
  bound, the TG effect is small; the fusion removes one kernel launch and one
  activation quantization per layer.
- FFN MMQ fusion: TQ2_0 is enabled in the AMD WMMA MMQ gate/up/GLU fusion path,
  which avoids two separate FFN gate/up launches and fuses the GLU epilogue.
- Small-kernel fusion: the final logit scale is folded into the existing
  SCALE -> TANH -> SCALE softcap fusion. The existing RMS norm/scale/residual,
  RoPE/cache, and sigmoid/multiply fusions remain active.
- Muse Glimmer integrated GGUF: the LLM loader accepts the extra v.* / mm.*
  vision tensors in the same file (partial tensor load).
- Vulkan native TQ1_58: added `block_tq1_58` helpers and 32-bit multiply-high
  base-3 decoding in `types.glsl`, a dedicated `dequant_tq1_58.comp`, generic
  dequant/get-rows support, a dedicated `mul_mat_vec_tq1_58.comp` kernel, and a
  shared-memory chunk cache for `mul_mm.comp` (two 16-trit chunks decoded once
  per row and BK tile). Cooperative-matrix decode functions are also provided.
  On Radeon 8060S, PP64 = 335.08 t/s and TG32 = 6.48 t/s (previously TQ1_58
  fell back to CPU at about 1.55 t/s). Greedy output matches the TQ1_0 repack.
- Metal native TQ1_58: added `dequantize_tq1_58` plus base-3 helpers in
  `dequantize.h`, `kernel_mul_mv_tq1_58_f32` (and the MUL_MAT_ID template),
  `kernel_mul_mm_tq1_58_*` / tensor variants, and host pipeline selection. These
  kernels compile against the shared block definitions but were not
  hardware-tested in this Windows environment.
- GGUF tooling: gguf-py knows the TQ1_58 file types, implements TQ1_58 and FP4
  quantization matching the C reference, and llama-quantize accepts TQ1_58 and
  TQ1_58_HYBRID. The CUDA/HIP GET_ROWS path supports TQ1_58, and the CPU FP4
  dot product matches the E2M1 layout used by the GPU kernels.

## Build (Windows, AMD Radeon 8060S / gfx1151, ROCm SDK 7.15)

The local ROCm Python SDK is used as the HIP toolkit. The build needs the
ROCm clang/clang++ and hipcc, HIP_DEVICE_LIB_PATH, and the VS 18
developer environment:

    call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
    set ROCM_PATH=C:\Users\asus\AppData\Local\Programs\Python\Python312\Lib\site-packages\_rocm_sdk_devel
    set HIP_PATH=%ROCM_PATH%
    set HIP_DEVICE_LIB_PATH=%ROCM_PATH%\lib\llvm\amdgcn\bitcode
    set PATH=C:\Users\asus\.local\bin;%ROCM_PATH%\bin;%ROCM_PATH%\lib\llvm\bin;%PATH%
    cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 ^
      -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ^
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON ^
      -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=ON
    cmake --build build-hip --target llama-completion llama-mtmd-cli -j 16

Note: with ROCm SDK 7.15 + MSVC 14.52, isgreater/isless/isunordered
overloads in __clang_cuda_math_forward_declares.h and __clang_hip_cmath.h
conflict with the newer MSVC <cmath>. The local SDK headers were guarded with
#if !defined(_MSC_VER) for those overloads.

## Run (GPU)

Text-only GGUF, GPU offload all layers:

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "The capital of France is" -n 4 ^
      -c 512 -t 8 -ngl 99 --fit off

4-bit KV cache on GPU (Q4_0 and FP4 are compiled into the HIP FlashAttention
instances; use -fa on):

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "Hello" -n 4 -c 512 -t 8 -ngl 99 --fit off ^
      -ctk q4_0 -ctv q4_0 -fa on

Dedicated FP4 KV cache on GPU (E2M1 values with a FP16 scale per 64 values):

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "Hello" -n 4 -c 512 -t 8 -ngl 99 --fit off ^
      -ctk fp4 -ctv fp4 -fa on

Integrated vision GGUF (single file used as both model and projector):

    build-hip\bin\llama-mtmd-cli.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf ^
      --mmproj Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf ^
      --image test.png -p "Describe the image." -n 16 ^
      -c 512 -t 8 -ngl 99 --fit off --jinja

--jinja is required for the Muse Glimmer chat template in llama-mtmd-cli.
A separate official-compatible mmproj GGUF also works with the text-only model.

## Measured on this machine

AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads, -ngl 99,
all 53/53 layers on ROCm0 (llama-bench; PP/TG 5 repetitions, KV tests 3):

- default F16 KV: pp128 = 352.80 +- 11.09 t/s, tg64 = 21.68 +- 0.33 t/s
- Q4_0 4-bit KV + FlashAttention: pp128 = 345.29 +- 5.42 t/s, tg64 = 21.53 +- 0.19 t/s
- short-prompt reference (default KV): pp16 = 180.37 +- 0.69 t/s, pp64 = 297.00 +- 1.42 t/s
- CPU direct ternary-state LUT (32 threads): about 1.84 s/token (0.54 tok/s)
- CPU dequantizing path before the LUT change: about 2.0 s/token

The previous commit measured pp128 = 339.31 +- 14.38 t/s and tg64 = 21.78 +- 0.10 t/s.
The initial TQ1_58 GPU build measured pp128 = 151.39 +- 1.67 t/s and tg64 = 19.86 +- 0.03 t/s.
The prompt-processing gain comes from keeping the ternary FFN in the MMQ kernel
using the faster TQ2_0 shadow layout, and enabling the fused TQ2_0 gate/up/GLU
MMQ path. The decode gain comes from the paired two-row MMVQ dot products and
the VDR=4 Q4_1 path. The Q/gate and softcap fusions reduce launches but have a
small effect on decode because Q4_1 weight bandwidth dominates.

### Base-81 MMQ integration, CPU cache cleanup, and Vulkan TQ1_58

Measured on the same Radeon 8060S, 8 threads, -ngl 99, FP4 KV + FlashAttention,
pure text GGUF, short context (-p 128 -n 64 -r 2):

- Previous release (TQ2_0 MMQ shadow + separate base-81 decode shadows):
  pp128 = 358.29 +/- 2.04 t/s, tg64 = 22.57 +/- 0.26 t/s, about 10.0 GB of
  lazy shadow buffers.
- Integrated base-81 MMQ release: pp128 = 361.88 +/- 9.60 t/s,
  tg64 = 23.23 +/- 0.09 t/s, about 4.7 GB of lazy shadow buffers. Prompt
  processing and decode are neutral within run-to-run variance (one earlier
  run showed +2.9% TG; a later run while the machine was shared with other
  workloads measured 12.58 vs 12.86 t/s TG and 125.05 vs 141.09 t/s PP, so
  absolute numbers are resource-load dependent). Shadow memory drops by about
  5.3 GB deterministically.
- CPU fallback on 32 threads (-p 0 -n 32 -ngl 0): 2.98 +/- 0.02 t/s before the
  lock-free cache/range-invalidation changes, 3.44 +/- 0.04 t/s after (+15%).
- Vulkan native TQ1_58 (-p 64 -n 32 -ngl 99 -fa 1): PP64 = 335.08 +/- 3.05 t/s,
  TG32 = 6.48 +/- 0.08 t/s. The TQ1_0 repack on the same Vulkan build measured
  PP64 = 245.66 +/- 2.15 t/s and TG32 = 15.38 +/- 0.42 t/s, so the TQ1_0 file
  remains preferable for Vulkan decode, while the native TQ1_58 shader avoids
  the CPU fallback and is faster for prompt processing.

The pure text TQ1_58 and TQ1_0 greedy outputs matched on Vulkan and on ROCm0
(`The capital of France is Paris, and the capital of the United States is
Washington, DC.`). test-backend-ops passed 13/13 TQ1_58 and 16/16 TQ1_0
MUL_MAT cases on ROCm0; test-quantize-fns passed all CPU tests including row
cache invalidation after in-place row mutation.

### Final RDNA3.5 kernel pass (Stream-K and single-output Q4_1 MMVQ)

The final pass enables Stream-K with occupancy 3 for the fallback-free TQ2_0
and Q4_1 MMQ tiles on RDNA3.5 and adds a single-output Q4_1 MMVQ kernel for the
single-token O/K/V/LM-head/last-gate projections.

Measured on the same Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads,
-ngl 99, FP4 KV + FlashAttention, text-only GGUF:

- Short context (-p 128 -n 64 -r 5): pp128 = 354.16 +- 6.64 t/s and 387.72 +- 15.13 t/s
  in two final runs (PP variance is about +/-10-15 t/s), tg64 = 22.07 +- 0.13 t/s
  and 21.82 +- 0.30 t/s.
- Depth 2048 (-p 128 -n 64 -d 2048 -r 3): pp128 = 366.42 +- 5.29 t/s, tg64 = 20.99 +- 0.11 t/s.
- Alternating A/B runs on the same binary: Stream-K + occupancy 3 measured
  pp128 = 379.00/372.12 t/s vs 362.16/359.40 t/s for the previous occupancy-2
  tiled configuration (about +4% PP).
- Alternating A/B runs with and without the single-output Q4_1 kernel measured
  O projection cost 3.52 -> 3.22 ms/token and LM head cost 3.82 -> 3.68 ms/token
  (about 0.4 ms/token less in TG); end-to-end TG is within run-to-run noise.
- Verification on the final build: test-backend-ops Q4_1 102/102 and TQ2_0 51/51
  MUL_MAT tests passed; text-only FP4 KV generation produced coherent output.

### Single-token decode pass (K/V fusion and dedicated TQ2_0 MMVQ)

The decode pass fuses the K and V Q4_1 projections into one paired launch and
adds dedicated TQ2_0 MMVQ kernels for the fused FFN gate/up/GLU and FFN down
projections. The gate/up pair uses an interleaved pair shadow (gate block then
up block). All changes are in the GPU decode path; prompt processing still uses
the MMQ and TQ2_0 tile paths above.

Measured on the same Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads,
-ngl 99, FP4 KV + FlashAttention, text-only pure ternary GGUF, short context
(-p 0 -n 64 -r 2, six alternating runs in both orders):

- Baseline ee35ffb: tg64 = 21.90 t/s (21.93, 21.87, 21.91).
- New build: tg64 = 22.11 t/s (22.20, 22.02, 22.10), about +1.0% TG.
- Prompt processing is unchanged within run-to-run noise (about 365-385 t/s
  for pp128); the decode changes do not alter the MMQ path.
- Hybrid GGUF short TG: baseline 17.42 t/s (17.58, 17.26, 17.42), new build
  17.49 t/s (17.59, 17.58, 17.31), about +0.4% (within noise).

The TG variance is about +/-0.2 t/s between runs, so the gain is small. The
dedicated TQ2_0 gate/up and down kernels and the K/V pair fusion were each also
checked separately with alternating A/B runs and were kept because every
comparison was neutral or positive. Verification on the final build:
test-backend-ops Q4_1 102/102, TQ2_0 51/51, FLASH_ATTN_EXT 4740/4740, and
SET_ROWS 212/212 passed; greedy 16-token output matched the baseline exactly.

### FP4 GQA tile decode pass

On RDNA3.5, single-token FP4/FP4 decode with GQA now selects the FP4 GQA tile
kernel (ncols2 = 16) instead of the vector kernel when the head size is 128 and
the GQA tile conditions hold. The FP4 tile kernel keeps 16 query heads per
block and shares the FP4 K/V loads across them, which measured faster at both
short context and depth 2048.

Alternating A/B against ee35ffb on the same machine, 8 threads, -ngl 99, FP4 KV + FlashAttention, text-only pure ternary GGUF:

- Short context (-p 0 -n 64 -r 2, balanced order): ee35ffb 22.01 t/s
  (22.09, 22.16, 21.79) vs new build 22.33 t/s (22.41, 22.32, 22.25), about
  +1.4% TG. This includes the K/V fusion and dedicated TQ2_0 MMVQ changes.
- Depth 2048 (-p 0 -n 64 -d 2048 -r 2, balanced order): ee35ffb 21.09 t/s
  (20.90, 21.27) vs new build 21.40 t/s (21.64, 21.15), about +1.5% TG.
- Prompt processing is unchanged within run-to-run noise.

The APU clock varies between runs (about +/-0.3 t/s for tg64), so the absolute
numbers should be compared only within the alternating runs. Verification on
the final build: test-backend-ops Q4_1 102/102, TQ2_0 51/51, FLASH_ATTN_EXT
4740/4740, and SET_ROWS 212/212 passed; greedy 16-token output matched the
baseline exactly.

Measured device copy bandwidth on this machine is about 209 GB/s total
(read+write), and a read-only kernel reaches about 239 GB/s, consistent with the
LPDDR5 quad-channel integrated memory. The TQ2_0 shadow makes one decode pass
read about 9 GB of weights, so the read-bandwidth ceiling is roughly 26.6 tok/s;
the remaining gap is attention/Q4_1 layer overhead and kernel efficiency.

## FP4 KV cache (GGML_TYPE_FP4)

This branch implements a dedicated FP4 KV cache type for K and V caches:

- GGML type: GGML_TYPE_FP4 = 145 (fp4)
- block size: 64 values, 34 bytes per block: 32 bytes of packed E2M1 nibbles + 2-byte FP16 scale
- E2M1 values: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign; low nibble = element 2j, high nibble = element 2j+1
- quantization: FP16 scale = amax / 6, then nearest E2M1 code
- rate: 4.25 bits/weight, 5.6% smaller than Q4_0 (4.5 bits/weight) and 73.4% smaller than F16
- KV cache memory for Muse Glimmer 1.5: 14,144 bytes/token vs 14,976 bytes/token for Q4_0
- CLI: -ctk fp4 -ctv fp4 -fa on

Implementation:

- CPU reference: quantize_row_fp4_ref, dequantize_row_fp4, and ggml_vec_dot_fp4_q8_0
- CUDA/HIP: FP4 set_rows quantization; dedicated FP4 -> F16/BF16/F32 conversion kernel;
  FP4/FP4 FlashAttention tile kernel with a shared-memory 16-entry half LUT, GQA
  ncols2=16 decode path, and RDNA3.5 config (256 threads, occupancy 4, nbatch_fa=32,
  nbatch_K=64); FP4/FP4 FlashAttention vector kernel
- CMake: fp4-fp4 is included in the default GGML_CUDA_FA_QUANTS list

Verification:

- test-backend-ops: FLASH_ATTN_EXT 4722/4722 and SET_ROWS 212/212 tests passed
- FP4 KV sample generation, integrated VL GGUF, and CPU fallback path tested

Measured on this machine (same alternating-run setup as above):

- short context (-p 128 -n 64): FP4 pp128 = 359.9 t/s, tg64 = 21.28 t/s vs Q4_0
  pp128 = 360.9 t/s, tg64 = 21.15 t/s (TG +0.6%, PP within noise)
- depth 2048 (-p 128 -n 64 -d 2048): FP4 pp128 = 326.6 t/s, tg64 = 20.61 t/s vs
  Q4_0 pp128 = 326.3 t/s, tg64 = 20.26 t/s (TG +1.7%, PP within noise)
- F16 reference: short pp128 = 372.6 t/s, tg64 = 21.53 t/s; depth 2048 pp128 = 345.4 t/s,
  tg64 = 21.01 t/s (faster, but uses 3.76x the KV memory of FP4)

PP variance is about +/-10-15 t/s between runs, so the FP4 PP difference is within noise.
The FP4 cache is lossy and can slightly change greedy continuations.

## MTP / drafter
Muse Glimmer 1.5 has no built-in MTP head or nextn tensors. The separate
DFlash-2 drafter checkpoint and its local files have been removed; inference
uses the target model alone.

## Scale QAT and hybrid variant

Naive per-group ternary PTQ gave a WikiText-2 PPL of 64.70 +/- 2.29 (32 chunks of
512 tokens, FP4 KV + FlashAttention) against 6.305 +/- 0.18 for the official
Q4_K GGUF. Two QAT scale passes were added using WikiText-2 tokens collected
from the official Q4_K model (the initial pass used 2,048 train tokens; v2 uses
6,144 train and 2,048 validation tokens):

- Pure ternary QAT: initialize scales with an imatrix-weighted ternary
  least-squares solution, then run 60 steps per layer of scale-only QAT with
  cosine LR, gradient clipping and 6,144 train tokens (2,048 validation tokens),
  minimizing MSE against the official Q4_K FFN output. Trits stay fixed during
  training by default and can be recomputed only when validation MSE improves;
  a layer-0 check found the recomputed trits equal to the originals. PPL is
  16.93 +/- 0.51 and mean KLD vs official logits is 1.178 +/- 0.015, down from
  19.38 +/- 0.59 and 1.325 +/- 0.016 for the 30-step run.
- Hybrid QAT: keep `gate_proj` and `up_proj` ternary and fix `down_proj` to the
  exact source INT4 (GGUF Q4_1). Run 60 steps per layer of gate/up scale-only
  QAT with cosine LR, gradient clipping and validation-gated trit recomputation
  against the same target. PPL is 9.25 +/- 0.27 and mean KLD is 0.503 +/- 0.009,
  down from 9.88 +/- 0.29 and 0.572 +/- 0.009 for the 40-step run; validation
  kept the original trits in every layer. This variant is stable on
  `llama-server` chat completions; the pure ternary model can repeat or break
  the channel format on chat prompts.

The pure QAT script also exposes optional trit training
(`--trit-ste --trit-lr 0.02`, with `--trit-freeze-zeros` to keep zero trits
fixed). In a layer-0 validation check, sign-based straight-through updates
over-fitted the 6,144 training tokens (validation relative MSE 0.6617 vs 0.0199
without trit updates; recomputed trits gave 0.1224), so the published pure v2
model keeps fixed trits. For an intermediate-quality variant,
`convert_ffn_down_q4_1.py --layers L0-L1` converts only the selected layers'
`down_proj` matrices to Q4_1, providing a size/quality point between the pure
and hybrid files.

Reference points on the same chunks: official Q4_K with F16 KV has PPL
6.241 +/- 0.178; the hybrid model with F16 KV has PPL 9.657 +/- 0.281; replacing
all FFN weights with exact source Q4_1 gives PPL 6.305 +/- 0.180. FP4 KV
therefore costs about 1% PPL on the official model and 2.3% on the hybrid model.

The pure ternary model is published at
https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF and the
hybrid model at
https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF.

## Deployment and reproducibility

- `scripts/muse-glimmer/` contains CLI-driven versions of the base quantizer,
  TQ1_58 header upgrade, imatrix + activation calibration, pure and hybrid QAT
  scripts, metadata patcher, and Windows launcher/download scripts.
- `tools/calib-dump` dumps `ffn_norm-<layer>` inputs and `ffn_out-<layer>`
  targets for all 52 layers from the official GGUF. All token logits are
  requested so the last layer is evaluated for every token.
- File types `LLAMA_FTYPE_MOSTLY_TQ1_58` (144) and
  `LLAMA_FTYPE_MOSTLY_TQ1_58_HYBRID` (145) were added so GGUF metadata no longer
  reports the inherited `Q4_K - Small` label.
- Windows gfx1151 prebuilt binaries are published on the fork's GitHub
  Releases. The release includes the minimal ROCm runtime DLLs, launchers using
  `-ngl 99 --fit off -ctk fp4 -ctv fp4 -fa on`, download helpers for the TQ1_0
  repacks, and the repacker/QAT scripts under `scripts/`.
- Tests and CI: `test-quantize-fns` now covers TQ1_58 roundtrip, imatrix
  weighting, and CPU row-cache invalidation after overwriting a cached row;
  `gguf-py/tests` covers TQ1_58/FP4 quantizers and lossless repacking.
  `.github/workflows/muse-glimmer.yml` runs the CPU test suite and a Vulkan
  shader/backend build on Ubuntu runners.
- Direct packed TQ1_58 MMVQ (removing the TQ2_0 shadow) was tested and reverted:
  base-3 decoding lowered TG from about 22.1 to 8.97 tok/s. A fused RoPE + FP4
  SET_ROWS kernel was also tested; it produced identical output and neutral
  end-to-end performance within run-to-run noise.

## Compatibility with TQ1_0 and upstream tooling

`scripts/muse-glimmer/repack_tq1_0.py` converts TQ1_58 tensors to the standard
TQ1_0 layout and back without changing any trit or FP16 scale. Both types use
256-weight blocks with one FP16 scale; only the byte packing differs. The script
rewrites GGUF offsets and sizes in a streaming pass, updates `general.file_type`
and the Muse Glimmer layout metadata, and verifies the trit and scale round trip
for every chunk. Other tensor types are sized with the gguf-py quantization
table, so mixed-type GGUFs repack as well, and `--jobs` parallelizes conversion
across tensor workers.

    python scripts/muse-glimmer/repack_tq1_0.py \
      --src Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf \
      --dst Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf

    python scripts/muse-glimmer/repack_tq1_0.py \
      --src Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf \
      --dst Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_58.gguf --to tq1_58

The default direction adds one byte per 256 weights: the pure text tensor
payload grows by 80,990,208 bytes and the GGUF file grows from 8,761,160,864 to
8,842,151,040 bytes. The default `general.file_type` becomes TQ1_0 (36).
`--file-type keep`, `tq1_58` and
`tq1_58_hybrid` are also available, and `--dry-run` prints the plan without
writing.

Verification on this machine: converting the pure text GGUF took 284.5 s
sequentially, 146.1 s with `--jobs 8` in the first comparison, and 106.5 s for
the regenerated v2 file; the parallel outputs were byte-identical to the
sequential SHA-256 (`58c22c77...`) with per-chunk verification. The CPU
row-cache test also verifies that overwriting a TQ1_58 row in place refreshes
its shadow. The fork produced identical greedy 16-token output from
the TQ1_58 original and the TQ1_0 repack. The repacked file also loaded and ran
on an unmodified upstream llama.cpp build at base commit b580dc1 (CPU, text-only
model), producing the same tokens. On the fork, llama-bench tg64 with FP4 KV and
FlashAttention measured 22.50 +/- 0.07 t/s for the TQ1_58 original and
22.32 +/- 0.02 t/s for the TQ1_0 repack, so the standard layout runs at the same
speed within run-to-run variance.

The integrated VL files use the same lossless repack. All non-FFN tensors,
including the vision encoder and projector, are copied unchanged: the pure VL
file grows from 10,425,454,592 to 10,506,444,800 bytes and the hybrid VL file
from 13,314,105,344 to 13,368,098,816 bytes. Both VL TQ1_0 files were run on
the fork with `llama-mtmd-cli` and a vision prompt; the hybrid VL file produced
a coherent description. With F16 KV the hybrid VL TQ1_0 output matched the
TQ1_58 original exactly; with FP4 KV the continuation can differ because FP4 KV
is lossy and sensitive to small kernel accumulation-order differences. The
integrated VL loader is fork-specific, so the unmodified upstream check above
uses the text-only files.

Tooling notes:

- `llama-quantize` accepts `TQ1_58` (ternary gate/up/down, Q4_1 elsewhere) and
  `TQ1_58_HYBRID` (ternary gate/up, Q4_1 down and elsewhere). Without `--pure`,
  both reproduce the published tensor layout; `--pure` quantizes all eligible
  tensors to the selected type. When `--imatrix` is supplied, the TQ1_58 scale
  calibration uses the per-row imatrix weights for its weighted mean-absolute
  initialization and iterative refinement; output without an imatrix is
  unchanged. The model loader also recognizes TQ1_58 when guessing a missing
  file type.
- gguf-py exposes `GGMLQuantizationType.FP4 = 145` and the TQ1_58 file types
  144/145. Its TQ1_58 quantizer matches the C reference byte-for-byte, and its
  FP4 quantizer/dequantizer matches the C E2M1 block layout.
- CPU FP4 `vec_dot` now maps the two Q8_0 sub-blocks to the matching half of the
  64-value FP4 block. This fixes the CPU fallback path used with `-ctk fp4
  -ctv fp4 -fa on`; test-quantize-fns FP4 dot error dropped from 1.06 to 0.023.
- The CUDA/HIP TQ1 shadow caches (TQ2_0 and base-81) are keyed by device,
  address, size and type, and entries are freed when the owning device buffer
  is released. On RDNA3.5/RDNA4_M only the shared base-81 cache is populated
  for TQ1_58/TQ1_0; the paired gate/up cache was removed. The CPU row cache is
  invalidated through the same buffer lifecycle hook plus set/clear/copy paths.
- Vulkan native TQ1_58 was verified on the Radeon 8060S (PP64 335.08 t/s,
  TG32 6.48 t/s); the TQ1_0 repack remains faster for Vulkan TG (15.38 t/s).
  Metal TQ1_58 kernels are implemented but untested on this Windows system;
  NVIDIA CUDA compilation/execution also remains to be checked on hardware.

## License and attribution

This branch is an unofficial fork of ggml-org/llama.cpp. Upstream code and the
TQ1_58 modifications are distributed under the MIT License. See LICENSE in the
repository root. The llama.cpp name refers to the upstream project.

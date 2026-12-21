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

## Implemented backends

- CPU: dequantize_row_tq1_58, quantize_row_tq1_58_ref, and
  ggml_vec_dot_tq1_58_q8_0. The vec_dot keeps weights in packed base-3/base-81
  form and uses a per-thread activation LUT (81 ternary dot products per group
  of 4 activations), so no trit array is unpacked.
- CUDA/HIP (shared ggml-cuda sources): dequantize_tq1_58 for the
  conversion/cuBLAS path, vec_dot_tq1_58_q8_1, and a lazy device-side
  TQ1_58 -> TQ2_0 shadow conversion. TQ2_0 stores the exact ternary values
  as 2-bit codes in 66-byte blocks (64-byte qs + fp16 scale), so its existing
  optimized MMVQ/MMQ kernels can consume the shadow without base-3 decoding.
  The shadow adds about 0.97 GB for the 20.7B FFN weights. The GGUF file itself
  remains TQ1_58.
- RDNA3.5 MMQ: added TQ1_0 and TQ2_0 MMQ tile configs for gfx1150-gfx1153 and
  RDNA4_M, and routed TQ1_58 through the TQ2_0 MMQ path for prompt processing.
  This avoids expanding the FFN weights to F16 for hipBLAS. The WMMA path keeps
  I = 16 * nwarps (64 rows for 128 threads, 128 rows for 256 threads); the
  TQ2_0 J=16/32/64/128 configs and the Q4_1 J=48..128 configs use the
  128-thread/I=64 tile after measurement.
- RDNA3.5 MMVQ: single-token Q4_1 uses VDR=4 and two output rows per block;
  paired dot-product helpers share activation loads across the two rows.
  TQ1_0 keeps two rows per block, while the TQ2_0 shadow uses one row on this
  part after measurement (two-row TQ2_0 helpers are available for other archs).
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

4-bit KV cache on GPU (Q4_0 is compiled into the HIP FlashAttention
instances; use -fa on):

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "Hello" -n 4 -c 512 -t 8 -ngl 99 --fit off ^
      -ctk q4_0 -ctv q4_0 -fa on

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

Measured device copy bandwidth on this machine is about 209 GB/s total
(read+write), and a read-only kernel reaches about 239 GB/s, consistent with the
LPDDR5 quad-channel integrated memory. The TQ2_0 shadow makes one decode pass
read about 9 GB of weights, so the read-bandwidth ceiling is roughly 26.6 tok/s;
the remaining gap is attention/Q4_1 layer overhead and kernel efficiency.

## MTP / drafter

Muse Glimmer 1.5 has no built-in MTP head or nextn tensors. The separate
DFlash-2 drafter checkpoint and its local files have been removed; inference
uses the target model alone.

## License and attribution

This branch is an unofficial fork of ggml-org/llama.cpp. Upstream code and the
TQ1_58 modifications are distributed under the MIT License. See LICENSE in the
repository root. The llama.cpp name refers to the upstream project.

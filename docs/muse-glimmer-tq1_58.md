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
  TQ1_58 -> TQ1_0 shadow conversion. The shadow preserves the exact ternary
  values and fp16 scales (54-byte TQ1_0 blocks) and lets the optimized TQ1_0
  ternary MMVQ kernel and dequantization kernels run at full speed. The GGUF
  file itself remains TQ1_58.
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
all 53/53 layers on ROCm0 (llama-bench, 2 repetitions):

- default F16 KV: pp128 = 151.39 +- 1.67 t/s, tg64 = 19.86 +- 0.03 t/s
- Q4_0 4-bit KV + FlashAttention: pp128 = 153.69 +- 1.78 t/s, tg64 = 19.59 +- 0.02 t/s
- CPU direct ternary-state LUT (32 threads): about 1.84 s/token (0.54 tok/s)
- CPU dequantizing path before the LUT change: about 2.0 s/token

Measured device copy bandwidth on this machine is about 209 GB/s total
(read+write), consistent with the LPDDR5 quad-channel integrated memory.
The model reads about 8 GB of weights per generated token, so the practical
bandwidth ceiling is roughly 25 tok/s; the remaining gap is attention/Q4_1
layer overhead and kernel efficiency.

## MTP / DFlash

Muse Glimmer 1.5 has no built-in MTP head or nextn tensors. The official
companion is a separate DFlash-2 drafter checkpoint
(dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf). It can be enabled with
--spec-draft-model and --spec-type draft-dflash; in a quick test with the
ternary target it ran at about 16.1 tok/s, slightly below target-only
generation because the drafter was trained for the INT4 target.

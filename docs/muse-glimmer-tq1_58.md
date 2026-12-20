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
  ggml_vec_dot_tq1_58_q8_0 (used by mul_mat).
- CUDA/HIP (shared ggml-cuda sources): dequantize_tq1_58 for the
  conversion/cuBLAS path and vec_dot_tq1_58_q8_1 for the MMVQ path used
  for token generation. Prompt batches larger than MMVQ_MAX_BATCH_SIZE (8)
  take the existing cuBLAS conversion path.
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

AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads, -ngl 99:

- text generation: about 0.72 s/token (~1.4 tok/s) for the 1.58-bit FFN model
- 4-bit Q4_0 KV cache + FlashAttention: about 0.69 s/token
- CPU-only comparison (32 threads): about 2.0 s/token

The first GPU kernel is correctness-oriented: each lane decodes the base-3
chunks it needs from the 53-byte block. Further optimization (warp/shared
decode, dedicated MMQ tile kernel, native FP4 E2M1 KV cache) can be added
without changing the GGUF format.

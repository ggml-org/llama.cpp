# e2k patches

Out-of-tree patches needed to build current upstream llama.cpp on Elbrus
e2k8 with lcc. Apply with `git am` / `git apply` on top of the upstream
commit named in each file, then configure as shown.

## e2k-v2-upstream-b13124.patch

Applies to upstream `3a4d30417` (b13124-era, the tree that knows the
`qwen4` pre-tokenizer required by Qwen4-35B-A3B / arch `qwen4exp`).
Contents:

- `ggml/cmake/common.cmake` + `ggml/src/ggml-cpu/arch-fallback.h` —
  route `__e2k__` through the x86 SIMD path (lcc translates SSE2/AVX2
  intrinsics to native e2k-v6 vector ops; without this cmake sees
  `GGML_SYSTEM_ARCH=UNKNOWN` and falls back to scalar, ~9x slower pp).
- `ggml/src/ggml-cpu/arch/x86/quants.c` — q4_K dot-kernel H-patch
  (hoist shuffle constants out of the loop; +14% on the kernel).
- `src/llama-moe-cache.cpp`, `tools/mtmd/mtmd-subcontext.cpp` — lcc
  CTAD workarounds (`std::pair{...}` in range-for destructuring is not
  accepted; rewrite with explicit types).

Build recipe used for the deployed `~/bin` (verified Qwen4-35B-A3B
4/4 quality, tg ~3.5 t/s, pp512 5.14 t/s, t8):

```sh
cmake -B build-v2 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-march=elbrus-v6 -O3" \
  -DCMAKE_CXX_FLAGS="-march=elbrus-v6 -O3" \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF
cmake --build build-v2 -j8
```

`GGML_OPENMP=OFF` is mandatory for generation speed (+52%: lcc libomp
sleep-barriers cost ~170 us per graph node otherwise) and it also fixes
the multithreaded `llama-cli` SIGILL. Do not enable PGO: lcc 1.29
hangs on `arch/x86/repack.cpp` with `-fprofile-generate`.

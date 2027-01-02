# Block selection for CPU decode

This is a standalone correctness example for one query token per stream. It uses the existing ggml CPU flash attention operator. It does not change the server, the model graph or the default build.

A caller owns one index per layer, stream and KV head. The index stores two bits per key element plus F16 scales and offsets for each complete block of 32 tokens. It supports 128-dimensional F16 keys with a contiguous live prefix. Each new query ranks the complete blocks by their combined probability across the query group. Selection writes a mask shared by the heads in that group. The original F16 keys and values stay available.

Pass a fresh mask of zeros followed by negative infinities on every call. A mask with holes or a finite bias falls back to the original mask. The index rebuilds when the key pointer or stride changes or the live prefix shrinks. Call reset() before rewriting keys in place, shifting positions or reusing a cache slot.

## Run from the repository root on macOS or Linux

```sh
cmake -S . -B build-sparse -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DBUILD_SHARED_LIBS=ON
cmake --build build-sparse --target ggml -j 6
lib="$PWD/build-sparse/bin"
c++ -O2 -std=c++17 -Iggml/include examples/sparse-cpu/check.cpp -L"$lib" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$lib" -o build-sparse/check
build-sparse/check
```

A seven-head test checks that the selector combines independently normalized probabilities. The decode check compares CPU output with double-precision attention over the same selected tokens. It exercises one and three streams, one and six threads, a partial tail, index growth, changed queries, a cache reset, an all-block budget and mask fallback. At 32K, it checks that 64 of 1,024 blocks remain visible and that a high-scoring block is selected.

The selector uses floating-point queries and scalar scoring. Its timings cannot reproduce results from the separate optimized Xeon decoder. Matching the selected-token reference does not establish model quality.

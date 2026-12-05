# KV cache quantization

The KV cache grows linearly with the context and can dominate memory at long
contexts. `-ctk` / `-ctv` (`--cache-type-k` / `--cache-type-v`) choose the type
of the K and V cache independently. Attention still runs in f16/f32: only the
stored rows are quantized, and the attention kernel dequantizes them.

## Types

| type | bytes per element | block | note |
| --- | ---: | ---: | --- |
| `f32` | 4 | - | reference |
| `f16` | 2 | - | default |
| `bf16` | 2 | - | |
| `f8_e4m3` | 1 | - | |
| `q8_0` | 1.0625 | 34 B / 32 | close to f16 |
| `q5_1` | 0.75 | 24 B / 32 | |
| `q5_0` | 0.6875 | 22 B / 32 | |
| `q4_1` | 0.625 | 20 B / 32 | zero point, asymmetric blocks |
| `q4_0` | 0.5625 | 18 B / 32 | |
| `iq4_nl` | 0.5625 | 18 B / 32 | non-uniform 16-entry grid |

The cache size for one type is

```
bytes = n_ctx * n_layer * n_head_kv * n_embd_head * bytes_per_element
```

with one term for K and one for V. Layers with sliding-window attention only
keep `n_swa` tokens, so they stop growing once the context passes the window,
unless `--swa-full` keeps the full-size cache.

Example, Qwen3.5-4B (8 KV layers, 4 KV heads, head dim 256): 8192 elements
per token for K and for V, so 4.0 GiB at 128K in f16, 2.1 GiB in q8_0 and
1.1 GiB in q4_0.

## Quality and speed

The trade-off depends on the model, but the ordering is stable. Example,
Qwen3.5-4B on an RX 9060 XT (gfx1200), wikitext-2, KLD at 16K against f16 KV,
speed at 4096 prefill and 128K decode, peak VRAM at 128K:

| cache | bytes/elem | mean KLD | 99.9 % KLD | ES 99.9 % | pp4096 t/s | tg128 @128K | VRAM @128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 | 2 | 0 (base) | 0 | 0 | 4278 | 39.9 | 7448 MiB |
| q8_0 | 1.0625 | 0.00058 | 0.016 | 0.096 | 4228 | 42.8 | 5588 MiB |
| q4_1 | 0.625 | 0.00306 | 0.104 | 0.268 | 4225 | 47.4 | 4688 MiB |
| q4_0 | 0.5625 | 0.00390 | 0.151 | 0.439 | 4225 | 43.3 | 4560 MiB |
| q4u32 | 0.5625 | 0.00301 | 0.076 | 0.137 | 4206 | 43.6 | 4560 MiB |

q8_0 is close enough to f16 that the difference is hard to see, at half the
memory. q4_0/q4_1 are visibly lossy but usually fine for chat and retrieval;
q4_1 spends one extra bit and a zero point and gets a better mean than q4_0 at
long context, but its tail is heavier at 16K. Its kernel pair must be compiled
as well, otherwise decode converts K/V to f16 on every call.

`q4u32` (`--kv-q4-ls`) targets the tail. Stock q4_0 sizes the step for the largest value
in the block, so one outlier coarsens the grid for the other 31 values, and
the positions that suffer are the ones in the tail. The fitted writer keeps
the q4_0 footprint and the same kernels, but at 16K it cuts the 99.9 %
quantile by 49 % and `ES 99.9 %` by 69 % versus stock q4_0 (0.151 to 0.076 and
0.439 to 0.137), with the mean down 23 %. At 128K the deltas are 11 % and 16 %,
mean 10 %. The worst case is bounded by stock q4_0 because every block is
scored and the max-magnitude scale competes.

The advantage shrinks with context: at long context each position attends to
many rows, so a single badly quantized block matters less.

### Second model: Ministral 3 8B

Dense attention, 34 layers, head dim 128, Q4_K_M. KLD at 32K against f16 KV,
speed and peak VRAM at 32K:

| cache | bytes/elem | mean KLD | 99.9 % KLD | ES 99.9 % | pp32768 t/s | tg128 @32768 | VRAM @32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 | 2 | base | base | base | 1338 | 28.7 | 9618 MiB |
| q8_0 | 1.0625 | 0.00057 | 0.0154 | 0.0506 | 1314 | 30.2 | 7558 MiB |
| q4_1 | 0.625 | 0.00418 | 0.0916 | 0.204 | 1318 | 34.6 | 6596 MiB |
| q4_0 | 0.5625 | 0.00515 | 0.1549 | 0.367 | 1316 | 31.3 | 6459 MiB |
| q4u32 | 0.5625 | 0.00455 | 0.1082 | 0.248 | 1314 | 31.0 | 6459 MiB |

q4u32 cuts the mean KLD by 12 % and the 99.9 % quantile by 30 % against q4_0
at the same footprint. q4_1 is better at 16K and 32K, but its tail degrades
with context: at 64K it gives mean 0.00545 and ES 99.9 % 0.4505, while q4u32
stays at 0.00528 and 0.2259. At 64K the f16 cache peaks at 13.4 GiB and
q4_0/q4u32 at 7.7 GiB.

## Measuring the quality

Quantized KV changes the model output even when perplexity barely moves. The
supported way to measure it is `llama-perplexity --kl-divergence`: one run
saves the log-probabilities of the reference (f16 KV), the other compares a
candidate against them.

```sh
# reference, writes a large file (about 30 GiB for a 250k vocabulary at 128K)
llama-perplexity -m model.gguf -f wiki.test.raw -c 131072 --chunks 1 \
    -ctk f16 -ctv f16 --save-all-logits base.logits

# candidate
llama-perplexity -m model.gguf -f wiki.test.raw -c 131072 --chunks 1 \
    -ctk q4_0 -ctv q4_0 --kl-divergence --kl-divergence-base base.logits
```

Both runs must use the same context, chunk count and tokenizer. The report
contains the mean and median KLD, the percentiles, and the expected shortfall
of the tail (`ES 99.0%`, `ES 99.9%`). The expected shortfall is the mean of the
worst 1 % / 0.1 % token positions: a quantile only says where the tail starts,
the ES says how bad it is.

The values depend on the model, the corpus and the context, so measure your
own setup. As a rough guide, mean KLD below 0.005 is hard to notice in
generation, above 0.01 is usually visible.

## Fitted-step q4_0 writer

`--kv-q4-ls` (or `llama_context_params.kv_q4_ls`) writes q4_0 rows with a
scale that is fitted to the block instead of the max-magnitude value:

- the block stays the 18-byte `block_q4_0`, the reader and every attention
  kernel are unchanged, so the cache size is identical to q4_0;
- the fit is repeated on its own codes until the fp16 scale settles, and the
  candidate with the smallest error wins, including the max-magnitude scale,
  so with the default selection a block never gets worse than stock q4_0;
- it is implemented for the CPU and CUDA/HIP writers. Other backends ignore
  the flag and write stock q4_0, which is still valid because the layout and
  the decoder are the same.

The gain is mostly in the tail: at 16K the mean KLD drops by 23 %, the 99.9 %
quantile by 49 % and `ES 99.9 %` by 69 % versus stock q4_0. At 128K the same
comparison gives 10 %, 11 % and 16 %. The cost is a few extra passes over each
written row: about 1.7 % of prefill time on the CPU, and on a GPU the op is
about 1.8x slower (25 vs 45 microseconds for 4 MiB of rows on an RX 9060 XT),
which stays below the run-to-run spread of prefill.

On models with a k-pool indexer (glm5-next, qwen4exp) the pooled indexer keys
are still written with stock q4_0; only the per-token rows use the fitted
writer.

`GGML_Q4_0_LS_STOCK=0` drops the max-magnitude candidate from the selection.
It is meant for controlled comparisons, not for normal use.

## Backends

On CUDA/HIP the attention kernel must be compiled for the K/V type pair.
`GGML_CUDA_FA_QUANTS` selects the pairs (default: `q4_0-q4_0`, `q8_0-q8_0`,
`f16-f16`, `bf16-bf16`, `f8_e4m3-f8_e4m3`). A pair that is not compiled is
converted to f16 on every attention call, which is correct but much slower at
long context; for example `q4_1` decode at 128K drops from 47 to 23 tokens/s
when `q4_1-q4_1` is missing. `iq4_nl` is always converted on CUDA/HIP; the CPU
backend reads it directly.

`--kv-q4-ls` does not need a new kernel, it produces ordinary q4_0 blocks.

When the cache type is quantized and `n_embd_head` is a multiple of 64, the
keys and values are rotated with a Hadamard matrix before the write. This
spreads outliers and improves quantization. `LLAMA_ATTN_ROT_DISABLE=1` turns
it off for experiments; there is rarely a reason to.

# llama.cpp/example/batched-bench

Benchmark the batched decoding performance of `llama.cpp`

## Usage

There are 2 modes of operation:

- `prompt not shared` - each batch has a separate prompt of size `PP` (i.e. `N_KV = B*(PP + TG)`)
- `prompt is shared` - there is a common prompt of size `PP` used by all batches (i.e. `N_KV = PP + B*TG`)

```bash
./llama-batched-bench -m model.gguf -c 2048 -b 2048 -ub 512 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32 [-pps]

# LLaMA 7B, F16, N_KV_MAX = 16384 (8GB), prompt not shared
./llama-batched-bench -m ./models/llama-7b/ggml-model-f16.gguf -c 16384 -b 2048 -ub 512 -ngl 99

# LLaMA 7B, Q8_0, N_KV_MAX = 16384 (8GB), prompt is shared
./llama-batched-bench -m ./models/llama-7b/ggml-model-q8_0.gguf -c 16384 -b 2048 -ub 512 -ngl 99 -pps

# custom set of batches
./llama-batched-bench -m ./models/llama-7b/ggml-model-q8_0.gguf -c 2048 -b 512 -ub 512 -ngl 999 -npp 128,256,512 -ntg 128,256 -npl 1,2,4,8,16,32
```

## Sample results

- `PP` - prompt tokens per batch
- `TG` - generated tokens per batch
- `B` - number of batches
- `N_KV` - required KV cache size
- `T_PP` - prompt processing time (i.e. time to first token)
- `S_PP` - prompt processing speed (`(B*PP)/T_PP` or `PP/T_PP`)
- `T_TG` - time to generate all batches
- `S_TG` - text generation speed (`(B*TG)/T_TG`)
- `T` - total time
- `S` - total speed (i.e. all tokens / total time)

|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   128 |    128 |    1 |    256 |    0.108 |  1186.64 |    3.079 |    41.57 |    3.187 |    80.32 |
|   128 |    128 |    2 |    512 |    0.198 |  1295.19 |    5.029 |    50.90 |    5.227 |    97.95 |
|   128 |    128 |    4 |   1024 |    0.373 |  1373.96 |    6.878 |    74.44 |    7.251 |   141.23 |
|   128 |    128 |    8 |   2048 |    0.751 |  1363.27 |    7.344 |   139.43 |    8.095 |   252.99 |
|   128 |    128 |   16 |   4096 |    1.570 |  1304.68 |    8.455 |   242.23 |   10.024 |   408.60 |
|   128 |    128 |   32 |   8192 |    3.408 |  1201.73 |    8.801 |   465.40 |   12.209 |   670.96 |
|   128 |    256 |    1 |    384 |    0.107 |  1196.70 |    6.329 |    40.45 |    6.436 |    59.67 |
|   128 |    256 |    2 |    768 |    0.194 |  1317.45 |   10.239 |    50.00 |   10.433 |    73.61 |
|   128 |    256 |    4 |   1536 |    0.366 |  1399.03 |   13.960 |    73.35 |   14.326 |   107.22 |
|   128 |    256 |    8 |   3072 |    0.751 |  1363.92 |   15.110 |   135.54 |   15.861 |   193.69 |
|   128 |    256 |   16 |   6144 |    1.569 |  1304.93 |   18.073 |   226.64 |   19.642 |   312.80 |
|   128 |    256 |   32 |  12288 |    3.409 |  1201.35 |   19.223 |   426.15 |   22.633 |   542.93 |

### JSONL output

Pass `--output-format jsonl` to output JSONL instead of Markdown, á la

```json lines
{"n_kv_max": 2048, "n_batch": 2048, "n_ubatch": 512, "flash_attn": 0, "is_pp_shared": 0, "n_gpu_layers": 99, "n_threads": 8, "n_threads_batch": 8, "pp": 128, "tg": 128, "pl": 1, "n_kv": 256, "t_pp": 0.233810, "speed_pp": 547.453064, "t_tg": 3.503684, "speed_tg": 36.532974, "t": 3.737494, "speed": 68.495094}
{"n_kv_max": 2048, "n_batch": 2048, "n_ubatch": 512, "flash_attn": 0, "is_pp_shared": 0, "n_gpu_layers": 99, "n_threads": 8, "n_threads_batch": 8, "pp": 128, "tg": 128, "pl": 2, "n_kv": 512, "t_pp": 0.422602, "speed_pp": 605.770935, "t_tg": 11.106112, "speed_tg": 23.050371, "t": 11.528713, "speed": 44.410854}
```

## Mixed prefill and decode step

Use `--mixed-step S,D,P[,O]` to compare one server-style mixed step with the same tokens submitted in two consecutive calls. For example:

```bash
./llama-batched-bench -m model.gguf -c 4096 -b 256 -ub 64 \
  --mixed-step 8,128,64 --mixed-step 8,128,64,32 --mixed-reps 7
```

- `S`: number of active decode sequences; each gets one token.
- `D`: existing cache length of each decode sequence.
- `P`: number of tokens in the new prompt chunk, after the decode tokens.
- `O`: existing cache length of the prompt sequence (optional, defaults to 0).

One separate sequence holds the prompt, so `S` must be less than the library's parallel sequence limit.
The mixed call submits the `S` decode tokens followed by the `P` prompt tokens, with outputs requested for each decode token and the last prompt token.
The split path submits the same decode tokens and prompt chunk in that order, with the same output requests.
Both paths start from the same deterministically rebuilt KV state.
Model loading, KV setup, and warm-up are excluded from the timing.
The end-to-end split trial synchronizes only after both calls.
A separate split trial synchronizes after each call to time decode and prefill individually, with the same starting KV state and call order.

This mode requires a causal decoder-only attention model and always uses unified KV, even if `-no-kvu` is set.
The combined `S+P` tokens must fit `-b`; if they exceed `-ub`, llama.cpp processes the batch in multiple microbatches.
The context must hold at least `S*(D+1)+O+P` tokens.
Repeat `--mixed-step` for more shapes.
Do not combine it with `-npp`, `-ntg`, `-npl`, `-pps` or `-tgs`.

The table reports the median time in microseconds for each path.
Set `--mixed-reps` to an integer from 1 to 1000 to change the number of timed trials per path (default: 5).
A positive split-minus-mixed value means mixing was faster.
Use `--output-format jsonl` for one record per shape with `mode: "mixed-step"` and the timing fields `mixed_us`, `split_us`, `split_minus_mixed_us`, `decode_only_us`, and `prefill_only_us`.
The last two fields come from the separate trial and are not used to compute `split_us`.
This is a model-step benchmark, not end-to-end server latency.

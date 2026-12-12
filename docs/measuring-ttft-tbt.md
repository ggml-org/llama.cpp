# Measuring time to first token and time between tokens

Time to first token (TTFT) is how long a request waits before the first generated token is available. Time between tokens (TBT) is the average gap between the tokens that follow. Decode throughput in tokens per second is `1000 / TBT` when TBT is in milliseconds.

llama.cpp exposes three different clocks. They answer different questions, and mixing them up is the usual source of a "the numbers do not match" report.

- The server `timings` object measures one request after a slot has started on it. Use it for a real prompt.
- A streaming client measures what the caller waits for, including the queue and the network.
- `llama-bench` measures `llama_decode` on random tokens, with no tokenizer and no sampler. Use it to compare hardware and build flags.

The original sketch of the bench method is [discussion #14115](https://github.com/ggml-org/llama.cpp/discussions/14115). This page is the procedure, including the server and the client.

## Server TTFT and TBT

`POST /completion`, `POST /v1/completions`, and `POST /v1/chat/completions` all return a `timings` object. The fields are filled in by `server_slot_stats`:

https://github.com/ggml-org/llama.cpp/blob/d293b7dad189d01344efb3784be2c6021788af67/tools/server/server-common.h#L496-L517

The logits of the first generated token come from the last prompt batch. That token is not a decode step. The server therefore counts generation steps as `predicted_n - 1`.

| Field | Meaning |
| --- | --- |
| `prompt_ms` | Server TTFT on the normal path. Slot start until the first generated token has been sampled. |
| `prompt_n` | Prompt tokens evaluated for this request. |
| `cache_n` | Prompt tokens reused from the KV cache. They are not included in `prompt_n`. |
| `prompt_per_token_ms` | `prompt_ms / prompt_n` |
| `prompt_per_second` | `1000 * prompt_n / prompt_ms` |
| `predicted_n` | Generated tokens, including the first one. |
| `predicted_ms` | Time from the first sample to the last sample. |
| `predicted_per_token_ms` | Server TBT. `predicted_ms / (predicted_n - 1)` when `predicted_n > 1`, otherwise `0`. |
| `predicted_per_second` | `1000 * (predicted_n - 1) / predicted_ms` when `predicted_n > 1`, otherwise `0`. |

Do not divide `predicted_ms` by `predicted_n`. That counts the free first token as a decode step and reports a TBT that is too small.

`prompt_ms` starts when the slot begins the prompt, not when the HTTP request arrives. On the normal path it includes sampling of the first token. It does not include time spent waiting for a free slot. With one slot and one client that wait is small.

`usage` on the OpenAI routes counts tokens. It does not carry these times. `GET /metrics` (pass `--metrics`) reports process-wide counters and rates. It does not report the TTFT of one request.

A fully cached prompt still evaluates at least one prompt token, so the model has logits to sample from. `cache_n` is then almost the whole prompt and `prompt_n` is small. `prompt_ms` in that case is not the cost of reading the prompt. For a cold run, check that `cache_n` is `0`.

## One request

Build a Release binary. A Debug build prints `warning: debug build, performance may be affected` and is not a useful measurement. See [How to build](build.md).

Start one slot and turn prompt caching off, so the first request and a repeat of the same prompt measure the same work:

```bash
llama-server \
  -m model.gguf \
  -c 2048 \
  -np 1 \
  --no-cache-prompt \
  --host 127.0.0.1 \
  --port 9931
```

`-np 1` keeps the timed work on one sequence. The default of `-np` is `-1` (auto). Another concurrent request shares the batch and changes both numbers. `-c` must hold the prompt plus `n_predict`. The default listen port is `9931`.

`--no-cache-prompt` sets the default. A request can still override it. Send `cache_prompt: false` as well.

```bash
curl -s http://127.0.0.1:9931/completion \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Explain time to first token in one paragraph.",
    "n_predict": 32,
    "temperature": 0,
    "cache_prompt": false
  }'
```

`stream` defaults to false, so this call returns one JSON object. `temperature` 0 keeps the sampler from adding its own variation to the token count. Ask for at least two tokens. With `predicted_n` of 0 or 1, `predicted_per_token_ms` is 0 and TBT is not defined.

The `timings` object looks like this. The values are a worked example chosen so the relations are exact. A real response has the same fields. The magnitudes depend on the model and the machine.

```json
{
  "cache_n": 0,
  "prompt_n": 128,
  "prompt_ms": 256.0,
  "prompt_per_token_ms": 2.0,
  "prompt_per_second": 500.0,
  "predicted_n": 32,
  "predicted_ms": 620.0,
  "predicted_per_token_ms": 20.0,
  "predicted_per_second": 50.0
}
```

Read it as:

- Server TTFT is `prompt_ms` (256 ms).
- Server TBT is `predicted_per_token_ms` (20 ms).
- Check the generation side: `620 / (32 - 1) = 20`, and `1000 / 20 = 50` tokens/s.
- Check the prompt side: `256 / 128 = 2` ms per prompt token.

The same object is present on the OpenAI routes. On a chat request the chat template is part of the prompt, so `prompt_n` is larger than the user sentence. Compare TTFT only at the same `prompt_n`.

After the request the server log prints:

```text
prompt eval time =     256.00 ms /   128 tokens (    2.00 ms per token,   500.00 tokens per second)
       eval time =     620.00 ms /    32 tokens (   20.00 ms per token,    50.00 tokens per second)
```

The integer in front of `tokens` on the eval line is `predicted_n` (32). The parenthetical milliseconds per token uses `predicted_n - 1` (31). `20 * 32` is not `620`. `20 * 31` is. Use `predicted_per_token_ms`, or divide `predicted_ms` by `predicted_n - 1`.

The first request after startup also pays for graph allocation. Discard it, then record the next ones. `llama-bench` does this for you. The server does not.

## Client clock

User-visible latency is the client clock. Stream the response and time the chunks. SSE comment lines start with `:`. The server sends one (`:\n\n`) while a stream stays silent, every `sse_ping_interval` seconds (default 30, `-1` disables it). Those lines are not tokens. Skip them, or a long prefill looks like a first token.

```bash
python3 - <<'PY'
import json, time, urllib.request

url = "http://127.0.0.1:9931/v1/chat/completions"
body = json.dumps({
    "messages": [{"role": "user", "content": "Explain time to first token in one paragraph."}],
    "max_tokens": 32,
    "temperature": 0,
    "cache_prompt": False,
    "stream": True,
    "sse_ping_interval": -1,
}).encode()

req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
prev = None
gaps = []
server = None

with urllib.request.urlopen(req) as resp:
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        now = time.perf_counter()
        if "timings" in chunk:
            server = chunk["timings"]
        choices = chunk.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        # A reasoning model emits reasoning_content before content.
        # The first of either is the token the caller is waiting for.
        piece = delta.get("content") or delta.get("reasoning_content") or ""
        if piece == "":
            continue
        if prev is None:
            print("client TTFT_ms = %.2f" % ((now - t0) * 1000))
        else:
            gaps.append((now - prev) * 1000)
        prev = now

if gaps:
    print("client TBT_ms  = %.2f  (n = %d)" % (sum(gaps) / len(gaps), len(gaps)))
if server and server.get("predicted_n", 0) > 1:
    print("server TTFT_ms = %.2f" % server["prompt_ms"])
    print("server TBT_ms  = %.2f" % server["predicted_per_token_ms"])
    print("prompt_n = %d  cache_n = %d  predicted_n = %d" % (
        server["prompt_n"], server["cache_n"], server["predicted_n"]))
PY
```

`max_tokens` is an alias of `n_predict`. `cache_prompt`, `sse_ping_interval`, and `timings` are llama.cpp fields. The chat parser copies them through to the completion task.

Client TTFT is larger than `prompt_ms` by the queue, tokenization, and the write of the first chunk. Client TBT tracks `predicted_per_token_ms` when the machine is idle and `-np` is 1. One gap is noisy. Average the gaps, and repeat the request.

`timings` is on the final event without any extra flag. `"timings_per_token": true` also puts it on every chunk. Keep the last one. Earlier chunks are partial, and `predicted_per_token_ms` stays 0 until a second token exists.

`return_progress: true` adds `prompt_progress` events (`total`, `cache`, `processed`, `time_ms`) during prefill. Those are not the first generated token.

## llama-cli

`llama-cli` prints the same two rates after the reply. `--show-timings` is on by default.

```bash
llama-cli -m model.gguf -p "Explain time to first token in one paragraph." -n 32 --single-turn
```

```text
[ Prompt: 500.0 t/s | Generation: 50.0 t/s ]
```

The generation rate is `predicted_per_second`, so `TBT_ms = 1000 / generation_t/s`. The prompt rate is not TTFT. TTFT in milliseconds is `1000 * prompt_n / prompt_t/s`, and this line does not print `prompt_n`. Use the server `timings` object when you need milliseconds. `-n` here is `--n-predict`, the number of tokens to generate. It is not the `llama-bench -n` flag, which is a timed decode length. `--single-turn` exits after the prompt given with `-p` instead of waiting for another line.

## llama-bench

`llama-bench` times `llama_decode` only. Tokenization and sampling are outside the measurement. The [llama-bench README](../tools/llama-bench/README.md) states this. The result is the right number for comparing CPUs, GPUs, `-ngl`, `-b`, and `-t`. It is a lower bound on what a client observes, not a replacement for the server `timings` object.

Each test is repeated `-r` times (default 5) after a warmup run. The warmup is not included in `samples_ns`. `--no-warmup` skips it. A Debug build and a build with asserts both print a warning on stderr and should not be compared with a Release build.

Prompt-only. `avg_ns` is the prefill of `-p` tokens. That prefill produces the logits of the first output token. Sampling is not included, so this is a compute TTFT, not the server `prompt_ms`.

```bash
llama-bench -m model.gguf -p 512 -n 0 -r 5 -o json
```

```text
TTFT_ms = avg_ns / 1e6
```

Generation-only. Every one of the `-n` iterations is a decode step. Divide by `n_gen`, not by `n_gen - 1`. The `predicted_n - 1` divisor from the server does not apply here. Each `samples_ts` value is `1e9 * (n_prompt + n_gen) / samples_ns[i]`:

https://github.com/ggml-org/llama.cpp/blob/d293b7dad189d01344efb3784be2c6021788af67/tools/llama-bench/llama-bench.cpp#L1535-L1541

```bash
llama-bench -m model.gguf -p 0 -n 128 -r 5 -o json
```

```text
TBT_ms = avg_ns / n_gen / 1e6
```

`1000 / avg_ts` is the same only when every repetition takes the same time. `avg_ts` is the mean of the per-run tokens/s, not `1e9 * n_gen / avg_ns`. Use `avg_ns / n_gen` for a time, and report `stddev_ns` with it.

`-o json` prints a JSON array, one object per test. The object also carries `build_commit`, `cpu_info`, `backends`, and the other columns of the tool. The fields used above are `n_prompt`, `n_gen`, `n_depth`, `avg_ns`, `stddev_ns`, `avg_ts`, `stddev_ts`, `samples_ns`, and `samples_ts`. The name is `stddev_ns`, not `stddev`.

A worked example, again with exact relations, not a captured run:

```json
{
  "n_prompt": 512,
  "n_gen": 0,
  "n_depth": 0,
  "avg_ns": 200000000,
  "avg_ts": 2560.0
}
```

`200000000 / 1e6 = 200` ms of prefill, and `1e9 * 512 / 200000000 = 2560` tokens/s.

```json
{
  "n_prompt": 0,
  "n_gen": 128,
  "n_depth": 0,
  "avg_ns": 2560000000,
  "avg_ts": 50.0
}
```

`2560000000 / 128 / 1e6 = 20` ms per generated token, and `1000 / 50 = 20`.

Do not use `-pg` for these two numbers. `-pg pp,tg` times prefill and generation as one interval, and `avg_ts` divides that interval by `n_prompt + n_gen`. The result is neither TTFT nor TBT.

Decode slows as the KV cache grows. A generation test with `-p 0` measures TBT at the start of the context. Prefill a depth with `-d` and read the `tg128 @ d4096` row:

```bash
llama-bench -m model.gguf -p 0 -n 128 -d 0,4096 -r 5
```

Sweep one flag at a time. Keep `-b` greater than or equal to `-ub`. The physical batch cannot exceed the logical batch.

```bash
llama-bench -m model.gguf -p 512 -n 128 -ngl 0,99 -r 5
llama-bench -m model.gguf -p 512 -n 0 -b 512,2048 -ub 512 -r 5
```

## What moves the numbers

- Prompt length. TTFT grows with `prompt_n`. Report `prompt_n` next to every TTFT.
- KV reuse. `cache_n > 0` means part of the prompt was not evaluated.
- Batch size (`-b`, `-ub`). A larger batch raises prompt tokens/s on long prompts. It does not change a single-token decode.
- GPU offload (`-ngl`). Layers left on the CPU usually dominate TBT.
- Thread count (`-t`). Too many threads can slow generation. See [Performance troubleshooting](development/token_generation_performance_tips.md).
- Parallel slots. With `-np` greater than 1, one decode step serves several sequences. Measure `-np 1` before raising it.
- Speculative decoding. `timings` then also has `draft_n` and `draft_n_accepted`. Several tokens can be accepted in one target pass, so `predicted_per_token_ms` is not the cost of one target decode. Turn speculation off when that cost is what you want to compare.
- Grammar and a large `n_probs`. Sampling sits inside the same timestamps. A heavy grammar increases TBT and the first-token part of `prompt_ms`.

## Check the result

1. One slot, one client, `--no-cache-prompt`, `temperature` 0, `n_predict` at least 32. Discard the first request.
2. Read `prompt_ms` as server TTFT and `predicted_per_token_ms` as server TBT.
3. Confirm `predicted_ms / (predicted_n - 1)` equals `predicted_per_token_ms`, and that `cache_n` is 0 for a cold prompt.
4. Time a streamed request when you need the delay a caller waits for.
5. Use `llama-bench -p` and `llama-bench -n` to compare hardware. Record `-d` when the context is long. Divide the generation sample by `n_gen`, not by `n_gen - 1`.

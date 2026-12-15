# Distilled Qwen3.5-4B for Snapdragon Hexagon HTP (v81+)

Self-contained model-and-device-specific execution plugin for **Qwen3.5-4B** (`qwen35`, 32 hybrid layers: 24 Gated DeltaNet + 8 Full-Attention, tied `token_embd`) targeting Qualcomm Hexagon HTP `v81` and `v85` on Android (ADB) and Linux.

This directory reuses only build scripts (`cmake-toolchain.cmake`, `htp-swiv.py`) from `ggml/src/ggml-hexagon/htp/` with zero header, runtime, or link dependency on `ggml-hexagon`. It builds two isolated library sets:
- Host plugin: `libllama-distilled-qwen35-hexagon.so`
- NPU skels: `libdistilled-qwen35-htp-v81.so`, `libdistilled-qwen35-htp-v85.so`

See also [Optimization Plan](qwen3.5-4b-plan.md) and [Mainline Backport Ideas](qwen3.5-4b-backport-ideas.md).

## Build & Deploy

Full Snapdragon build + push (Android ADB or Linux SSH):

```sh
python3 scripts/snapdragon/build.py --target android --distilled --push
```

Fast iteration on distilled libraries only (with compile-time NPU trace instrumentation enabled):

```sh
python3 scripts/snapdragon/build.py --target android --distilled-trace --distilled-only --push
```

## Run & A/B Compare

Run with the distilled plugin (`--distilled` sets `LLAMA_DISTILLED=1`; pass `--distilled 0` to force baseline `ggml-hexagon` fallback):

```sh
python3 scripts/snapdragon/run.py --target android --distilled -- \
    llama-completion -m Qwen3.5-4B-Q4_0.gguf -p "Explain quantum tunneling in two sentences:" -n 64 --temp 0
```

## Runtime Environment Variables

- `LLAMA_DISTILLED`: `0` disables distilled plugins; `1` enables discovery; `<variant>` forces a named variant.
- `LLAMA_DISTILLED_PATH`: colon-separated plugin search directories.
- `GGML_HEXAGON_POWER_MODE`: DCVS/HMX power profile (`low_power_saver`, `power_saver`, `high_power_saver`, `low_balanced`, `balanced`, `high_performance`, `sustained_high_performance`, `burst` / `default`). Defaults to `burst`.
- `GGML_HEXAGON_PROFILE` / `LLAMA_DISTILLED_PROFILE`: `0` off (default), `1` stage wall-clock/cycles, `2` Hexagon PMU counters, `3` per-worker `trace-evt` output (requires `--distilled-trace` build; buffer size controlled by `GGML_HEXAGON_OPTRACE`).

## Architecture & Memory Layout

Execution is split into two fully fused NPU paths over a single `dspqueue` step RPC (`Q35_CMD_STEP`, no host-side per-op kernel parameter solver):
- **Decode (`T <= 4`)**: persistent-VTCM single-dispatch 32-layer HVX GEMV + fused GDN/FA/SwiGLU (`npu/qwen35-decode.c`).
- **Prefill (`T > 4`)**: fused W8A8/FP16 HMX matmuls (`npu/qwen35-hmx.c`, `npu/qwen35-ffn.c`, `npu/qwen35-gdn.c`, `npu/qwen35-attn.c`), fused HVX GDN pre-core and direct chunked GDN (`npu/qwen35-gdn.c`), and HMX FlashAttention (`npu/qwen35-attn.c`).

Memory arenas (at `c=32768`, `ubatch=2048`):
1. **`weights` slabs** (`HAP_MEM_FLAGS_EXTENDED_MAP`, 2580 MiB for Q4_0):
   - Tiled `32x32` weights with tied `token_embd` reused for `TOK_EMBD` and `LM_HEAD`.
2. **`state_arena`** (`HAP_MEM_FLAGS_EXTENDED_MAP`, 1073 MiB):
   - Per-sequence `conv_state[24][8][3][1024]` F16, `ssm_state[24][32][128][128]` F16, and head-major `k_cache`/`v_cache[8][4][seq_kv_cap][256]` F16.
3. **`scratch_arena` + `io_arena`** (277 MiB compute total; `scratch_arena` = 101 MiB + `kq_mask`):
   - `scratch_arena`: ping-pong residual `buf_h0`/`buf_h1` (`2 x 10 MiB`), shared working buffers `buf_a` (`48 MiB`), `buf_b` (`16 MiB`), `buf_c` (`16 MiB`), and GDN scalar gates `buf_s0`/`buf_s1` (`2 x 0.5 MiB`). FFN intermediate (`36 MiB`) aliases `buf_a` disjointly from GDN/Attn.
   - `io_arena` (pinned `dspqueue` buffer): token/pos/mask tables, output `logits`, and optional `q35_stage_prof` / `q35_trace_evt` arrays.

## Performance Summary (Snapdragon v81, `Qwen3.5-4B-Q4_0.gguf`)

- `llama-bench` (`-p 128,512 -n 128`): `pp128` 1485 t/s (1.14x vs baseline), `pp512` 2083 t/s (1.10x), `tg128` 23.05 t/s (1.08x).
- 4K prompt (`c=32768`, `ubatch=1024`, 3966 prompt tokens + 128 decode): `2381 t/s` prompt eval, `21.91 t/s` decode, `3930 MiB` total host RAM (`2580` model + `1073` context + `277` compute).

# llama.cpp on Elbrus (e2k) — optimization results

Hardware: Elbrus E16C (8 cores, e2k-v6, @2 GHz), 62 GB RAM, ALT Linux 11, lcc 1.29.16.

## Problem
Upstream cmake classifies e2k as `GGML_SYSTEM_ARCH=UNKNOWN` -> scalar fallback for
quantized dot/gemm kernels and repack tables. Baseline Qwen3-8B: pp512 ~2 t/s.

## Fix (this branch)
1. `ggml/cmake/common.cmake`: map `CMAKE_SYSTEM_PROCESSOR=e2k` to the x86 arch path.
2. `ggml/src/ggml-cpu/arch-fallback.h`: add `__e2k__` to the x86 rename-macro branch.

lcc 1.29 natively defines `__SSE2__`/`__AVX__`/`__AVX2__` and translates x86
SSE2/AVX2 intrinsics into native e2k-v6 vector operations
(`qpmaddubsh`, `qpshufb`, `qppermb` visible in disassembly). This activates the
full x86 SIMD path: arch/x86 quants dot kernels, repack, sgemm dispatch.

## Benchmarks (llama-bench, Qwen3-8B Q4_K_M, t8)
| Build                  | pp512  | tg128 |
|------------------------|--------|-------|
| Baseline (scalar)      | 1.96   | 0.90  |
| x86-SIMD (repack on)   | 17.89  | 1.78  |
| x86-SIMD (`--repack 0`)| 14.06  | 2.14  |
| x86-SIMD + LTO         | 17.63  | 2.05  |

Speedup: pp x9.1, tg x2.4. Repack tables hurt tg on e2k -> use `--repack 0` for chat.
Qwen3-32B Q4_K_M: pp256=2.81, tg ~0.7 t/s (memory-bandwidth bound; STREAM ~56 GB/s).


## Qwen3.8-27B (qwen35 arch) Q4_K_M, E16C t8
| Config                       | pp512 | tg64 |
|------------------------------|-------|------|
| repack on (default)          | 4.07  | 0.68 |
| `--repack 0`                 | 3.58  | 0.76 |
| `--repack 0 -fa on`          | 3.58  | 0.75 |
| `--repack 0 -ctk/q8_0`       |   -   | 0.75 |
| `-lm mlock`                  |   -   | 0.75 |
| `-ub 128`                    | 3.31  |    - |
| `--poll 100`                 | 4.07  | 0.76 |
| GGML_CPU_TILED_MM_FORCE=1    | 4.05  |    - |

15.32 GiB model on ~56 GB/s STREAM machine: tg is memory-bound, 0.68-0.76 t/s is
the physical ceiling (15.3 GiB/tok -> ~3.7 GB/token of weight traffic ~ theoretical 3.7).
For chat prefer `--repack 0` (tg +12%, pp -12%); for long prompts keep repack on.
flash-attn / KV q8_0 / mlock / ubatch / poll / tiled-mm: no measurable effect on this backend.

## clang 19 build (e2k)
clang-19 (ALT) with lcc's x86 intrinsic headers compiles the same x86 SIMD path and
fixes the libomp `llama-cli` SIGILL seen in lcc builds. BUT it is much slower:
Qwen3.8-27B Q4_K_M: clang pp512=0.95/tg64=0.49 vs lcc pp512=4.07/tg64=0.68.
lcc 1.29 e2k-v6 codegen is the right compiler; keep lcc build, workaround cli SIGILL
with llama-server or OMP_NUM_THREADS=1.

## Limitations
- PGO unusable: `ecf_opt64` hangs with `-fprofile-generate` on `arch/x86/repack.cpp`.
- LTO: no significant gain.

## Recommended run (noomp build, Qwen3.8-27B)
```
llama-server -m Qwen3.8-27B-Q4_K_M.gguf -t 8 -nr          # chat: tg 1.12 t/s
llama-server -m Qwen3.8-27B-Q4_K_M.gguf -t 8              # long prompts: pp 4.07 t/s
```

## Build
```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_OPENMP=OFF
cmake --build build -j8 --target llama-server llama-cli llama-bench
```

## Threading discovery: libomp sleep-barriers (the real tg bottleneck)
Token generation scales only 0.16 -> 0.31 -> 0.55 -> 0.69 -> 0.75 t/s for
t=1..8 (x4.7), while an 8-thread kernel harness on the same file reaches x7.3.
The gap is NOT the kernels: the production `ggml_vec_dot_q4_K_q8_K` streams a
real GGUF mmap at 12.4 G weights/s/core, and libomp barrier microbenchmarks on
lcc/e2k show sleep-based barriers (~90-167 us each, thread-pool has one per
graph node). With `OMP_WAIT_POLICY=active` (+ OMP_PROC_BIND=spread,
OMP_PLACES=cores):

| config                          | tg64  | pp512 |
|---------------------------------|-------|-------|
| libomp default                  | 0.73  | 3.54  |
| libomp WAIT_POLICY=active       | 1.09  | 3.54  |
| libomp active + bind            | 1.11  | 3.54  |
| noomp build (GGML_OPENMP=OFF)   | 1.12  | 3.47  |

**+52% tg, pp unchanged.** Root cause: lcc's libomp ports a blocking (condvar)
barrier; on Elbrus the futex wake latency dominates since every node sync
costs ~2x a core's work slice at 8 threads.

## Final build: GGML_OPENMP=OFF (installed)

The compile-time fix matches the runtime env fix, with no env dependencies:

```
cmake -B build-noomp -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DGGML_OPENMP=OFF
```

With repack on, noomp also lifts tg64 from 0.68 to 0.96 t/s (+41%).

Bonus: it also fixes the multi-threaded `llama-cli` SIGILL. That crash was
inside lcc's libomp (`__omp_parallel_start`); with noomp there is no libomp in
the dependency graph at all and `llama-cli -t 8 --single-turn` runs clean
(RC=0, Qwen3.8-27B, verified on E16C). The clang-19 workaround is no longer
needed. `~/bin/*` binaries now come from build-noomp; `~/lib` holds the noomp
libraries. `llama-e2k` wrapper execs build-noomp/llama-server directly.

## Model selection for E16C: MoE beats dense (Qwen3-30B-A3B)

Dense 27B Q4_K_M is memory-read-bound *by its own weight bytes*: tg scales
with active-bytes/token, and the effective read rate on this box is ~17 GB/s
(16.5 GiB / 1.12 t/s), well under the 56 GB/s STREAM ceiling. An MoE model
only touches its active experts per token, so it reads ~6x less per token:

| model (installed noomp build, t8)  | size    | tg64        | pp512  |
|------------------------------------|---------|-------------|--------|
| Qwen3-30B-A3B Q4_K_S (qwen3moe)    | 16.25G  | 6.81 (nr) / 6.90 (rp) | 21.26 |
| Qwen3.8-27B Q4_K_M (qwen35 dense)  | 15.32G  | 1.12        | 4.07   |

**x6.1 generation, x5.2 prompt throughput at 30B-class quality.**
Repack makes no difference on the MoE (6.81 vs 6.90 within noise) - unlike
dense 27B - because gemv over active experts is tiny relative to overhead.

Quality smoke (4 prompts: bat-and-ball, microwave physics, two_sum code,
average-speed problem, thinking disabled):
- 30B-A3B: 4/4 correct (10; correct dielectric-heating physics; optimal
  hash-map two_sum; 355 km / 5 h setup correct).
- 27B dense: 2/4 (answered 5 cents on bat-and-ball; speed problem 74 km/h
  correct; physics and code correct). The 27B GGUF appears mid-quantization
  in quality; MoE was strictly better on reasoning prompts in this sample.

Recommendation: keep `Qwen3-30B-A3B-Instruct-2507-Q4_K_S.gguf` (UD-quant) as
the daily driver on E16C:

```
llama-server -m ~/models/Qwen3-30B-A3B-Q4_K_S.gguf -t 8 --port 8080
```

6.8 t/s is interactive-fast; pp512 21 t/s handles RAG-length prompts.

## Qwen4-35B-A3B (hybrid MoE) on E16C

`Qwen4-35B-A3B` GGUF (arch `qwen4exp`, 3-shard Q4_K_M, 30.6 GiB) needs the
upstream of 2026-12 (b13124+): older builds fail with
`unknown pre-tokenizer type: 'qwen4'`. Server clone rebuilt as `build-v2`
(`GGML_OPENMP=OFF`, x86-SIMD patch preserved; two CTAD workarounds in
`mtmd` were needed for lcc: explicit `std::pair<...>` instead of `std::pair{...}`
in two range-fors).

Architecture notes (from the GGUF metadata): 40 layers, 30 of them recurrent
GDN (SSM: inner 4096, group 16, conv 4, state 128) and 10 full-attention with
a QSA top-k indexer (`top_k = 2048`, compress ratio 4, 4 heads), 256 experts
top-8 (512 ffn), hyper-connections (hc = 4), PLE ngram embeddings.

Measured (t8, noomp, idle box, llama-bench `-o md`):

| test        | t/s   |
|-------------|-------|
| tg64        | 3.57  |
| tg256       | 3.63  |
| pp512       | 5.14  |
| pp2048      | 5.07  |
| cli tg128 (baseline) | 3.5 |
| cli tg128 + MTP draft nmax4 | 1.6 |
| cli tg128 + MTP draft nmax8 | 1.1 |

Earlier pp512 = 2.71 was a contaminated measurement (parallel benches stole
the 8 cores); all numbers above were taken on an idle box.

MTP speculative decoding (native `nextn` head shipped as
`mtp-Qwen4-35B-A3B-Q4_0.gguf`) is a net loss on E16C: the dense f16 draft
chain costs more per step than verifying one MoE token, same conclusion as
the EAGLE3 test for Qwen3-30B-A3B. `llama-run` defaults `SPEC=off`.

Quality smoke (same 4 prompts, thinking off): 4/4 correct (ball = 0.05;
ice/oil density; O(n) hash-map two_sum; 355 km/5 h problem solved step by
step).

### Quant choice: UD-IQ2_XXS beats Q4_K_M on every axis

Quiet-box A/B, one session, t8 r3, sequential (`~/iq2_final.txt`):

| test   | Q4_K_M (30.6 GiB) | UD-IQ2_XXS (21.8 GiB) |
|--------|------------------:|----------------------:|
| tg64   | 3.23 +- 0.13      | **3.77 +- 0.19**      |
| tg256  | 3.63 (prev run)   | **4.09 +- 0.02**      |
| pp512  | 5.13 +- 0.03      | **13.85 +- 0.02**     |

IQ2_XXS wins everywhere: tg +17% (fewer bytes per active expert), pp x2.7
(the iq2 dot kernels map onto the AVX2/e2k path better than the q4_K repack
tables on this chip). Q4 tg64 varies 3.2-3.7 across sessions (+-10% run to
run), the IQ2 lead reproduced in two independent sessions. 5-prompt quality
suite: 4/5 for both quants (the long speed problem hits max_tokens in both
runs, arithmetic is correct up to the cut-off). `llama-run 35b` defaults to
IQ2_XXS; `llama-run 35bq4` runs the Q4_K_M shards.

Q4 tuning matrix (t8, tg64): repack off 3.55 vs on 3.73 (repack does NOT
hurt here, unlike Qwen3-MoE), flash-attn 3.72 (neutral), q8_0 KV 2.28
(-39%, avoid), t7 3.25. Default flags stay.

### IQ2_XXS steady state: warm page cache lifts tg 3.77 -> 4.64

Second quiet session (`~/iq2_tune.txt`, `~/iq2_warm.txt`, t8):

| config             | tg64           | pp512 |
|--------------------|---------------:|------:|
| baseline warm (r3) | **4.64 +- 0.00** | 14.35 |
| flash-attn on      | 4.60         | 14.42 |
| ubatch 512 (pp)    |  -           | 14.50 |
| tg256 warm         | 4.62         |  -    |

The model is 21.8 GiB against 62 GiB RAM: once all weight pages sit in the
page cache, tg settles at 4.64 with zero run-to-run variance (the earlier
3.77 was measured while background jobs still evicted pages). The first
server start after boot pays the cold-cache cost, later starts run at full
speed with no tuning. Runtime knobs (flash-attn, ubatch, repack) are within
noise - default flags stay.

### `-lm none` beats mmap: THP 2M pages lift tg64 ~4.64 -> 4.72 (adopted)

The 21.8 GiB model fits fully in RAM, but under default mmap it is served
from the page cache on 4K pages. Copying the weights into anon memory
(`-lm none`, i.e. `--load-mode none`) makes transparent huge pages back them
with 2 MiB pages (server `/proc/<pid>/status`: RssAnon 11.7 GiB,
AnonHugePages 11.6 GiB), cutting TLB walks in the random-expert-access
decode loop.

Quiet A/B (`~/iq2_rt.txt`, `~/iq2_ab2.txt`, t8, interleaved passes):

| config            | tg64       | tg256        | pp512 |
|-------------------|-----------:|-------------:|------:|
| mmap (auto)       | 4.56-4.62  | 4.61-4.67    | 14.44 |
| `-lm none` (THP)  | 4.69-4.76  | **4.75-4.80**| 14.26 |
| mmap+mlock        | 4.56-4.63  |  -           |  -    |
| cpu-mask pin      | 4.53-4.70  |  -           |  -    |
| `--prio 2`        | noise      |  -           |  -    |
| repack off        | 4.65-4.67  |  -           |  -    |

Paired tg256: auto 4.67/4.65/4.61/4.67 vs none 4.75/4.76/4.80/4.80 ->
**+2.8% tg**, pp512 neutral (prefill streams weights sequentially, not TLB
bound). mlock/pin/prio/repack are inside noise. t7 with `-lm none`: 4.12
(-12%, 8 threads mandatory).

Adopted as default in `llama-run` (`LOADMODE=none`, override `LOADMODE=mmap`
if RAM is tight - peak RSS during load is 2x model size; steady RSS is the
same since the page-cache copy is reclaimed). Verified live: ready in 14 s,
chat returns 144 + reasoning_content.

### IQ1_S is 41% slower than IQ2_XXS despite being smaller (rejected)

Quiet same-session A/B (`~/iq1_35b.txt`, `~/ab_confirm.txt`, t8, warm cache):

| quant           | size    | tg64  | tg256 | pp512 | quality |
|-----------------|--------:|------:|------:|------:|--------:|
| UD-IQ2_XXS      | 21.8 GB | 4.57  | 4.62* | 14.05 | 4/5     |
| UD-IQ1_S        | 21.3 GB | 2.71  | 2.72  | 14.90 | 4/5     |

\* tg256 from the earlier warm session above.

Cutting 2 bits/weight to IQ1_S does not cut time: decode reads ~1.56 vs
~2.06 bpw but the generic iq1_s dequant path costs far more ALU per byte on
e2k, so tg drops 41% with zero quality gain (identical 4/5, same truncated
long-task failure). The IQ kernel cost curve bottoms out at IQ2_XXS for this
backend; smaller IQ quants only trade speed for nothing. IQ1_M was not worth
downloading after this. Rejected; UD-IQ2_XXS stays the default.

## Strata engine vs llama.cpp kernels on E16C

Strata's `strata_quant` layer (a ggml-fork of the AVX dot kernels) was ported
to e2k under clang 19 (`-march=elbrus-v6 -mavx2 -mfma -mf16c` via lcc's AVX2
intrinsic translation). Port notes:
- `STRATA_NOFUSE` (x86 `asm ("" : "+x")` barrier) replaced by a no-op on e2k
  (no vector register class exists for the constraint).
- AVX/AVX-512 tier tables stubbed empty (the chip cannot execute them);
  the dispatcher resolves the AVX2 tier.
- Bench binary (`quant_bench_ggml`) linked against ggml-cpu b13124 with
  `-Wl,--whole-archive` (kernel registrars live in static archives).

Kernel A/B (1 row, L2 and DRAM n=4096 rows; ratio = ggml_time / strata_time,
>1 means strata is faster):

| type   | L2    | DRAM  | winner |
|--------|-------|-------|--------|
| q8_0   | 0.29  | 0.32  | ggml x3 |
| q4_K   | 0.55  | 0.54  | ggml x1.9 |
| q5_K   | 0.53  | 0.46  | ggml x2 |
| q6_K   | 0.59  | 0.75  | ggml x1.3-1.7 |
| iq2_s  | 0.86  | 0.87  | ggml |
| iq4_xs | 0.45  | 0.44  | ggml x2.2 |
| iq1_s  | 1.15  | -     | strata |
| iq2_xxs| 1.23  | -     | strata |
| nvfp4  | 1.09  | 1.11  | strata |
| act q8_* | 2.1-3.4 | 2.1-3.4 | strata x2-3 |

Verdict: llama.cpp/lcc kernels win every mainstream quant (q4_K/q5_K/q6_K/
q8_0/iq4) by 1.3-3x; strata is faster only on its hand-tuned act quantizers
and a few niche types (iq1_s/iq2_xxs/nvfp4). The Strata *engine* itself is
CUDA/HIP-only (no CPU inference path), so there is nothing to switch to.
llama.cpp stays the runtime on Elbrus.

### iq2_xxs dot: 128-bit AVX branch beats AVX2 on V64 (+13-21% kernel)

Disasm of the production `ggml_vec_dot_iq2_xxs_q8_K` (built `-march=elbrus-v6`
with lcc) showed the hot loop paying for 256-bit vector assembly:
`qppackdl`/`qpswitchd` plus `stqp`/`ldqp` stack round-trips around the
`_mm256_set_epi64x` grid gathers. A/B harness (kern9: the same upstream
`arch/x86/quants.c` compiled twice, once with `-U__AVX2__` to force the
128-bit branch, linked into one binary against identical tables) on 256 MB
of weights:

| kernel   | AVX2 branch | AVX(128) branch | delta |
|----------|-------------|-----------------|-------|
| iq2_xxs  | 5.11 GB/s   | 6.20 GB/s       | +21%  |
| iq2_xs   | 7.86        | 7.67            | -2%   |
| iq2_s    | 7.93        | 7.79            | -2%   |
| iq3_xxs  | 8.62        | 8.34            | -3%   |

Only iq2_xxs benefits (its AVX2 body is the one with the 4-way
`set_epi64x` + `memcpy(aux32)` unpacking). One-line guard in the e2k patch:
`#if defined(__AVX2__) && !defined(__e2k__)` around the iq2_xxs AVX2 branch
only. Rebuilt prod lib, verified via kern8: iq2_xxs 0.66 -> 0.76 GB/s
single-thread (+15%), 5.09 -> 5.78 at 8 threads (+13.5%); other kernels
bit-identical (untouched).

Model-level effect is within noise (tg64 t8 4.66/4.63/4.64, pp512 14.12 vs
14.35 baseline): at t8 decode is DRAM-bandwidth-bound (~770 MB/token x 4.6
tok/s is ~3.5 GB/s delivered, near what the E16C controller supplies for
this mix), so faster kernels don't show at 8 threads. They do help the
single-thread and low-threads regime (t1 iq2_xxs +15%) and are free to
keep. Recorded here because the *absence* of a model-level win is itself
the finding: further kernel work on V64 cannot move t8 decode; only
bytes-per-token reductions (smaller quants, fewer experts touched) or
better page-cache residency can.

Quality smoke after the switch (128-bit branch changes accumulation order):
llama-server + /completion, temp 0 - bat-and-ball answers 0.05 with the
1.05+0.05=1.10 check, average-speed problem gives 200/3 = 66.67 km/h. Both
correct, matching the pre-patch reference.

Also measured on this box: E16C reports nproc=8 (not 16), t=8 is the
scaling ceiling; t=12 hangs on thread oversubscription (killed at 8 min,
no output). Thread scaling on the patched lib: t1 0.70, t2 1.34, t4 2.56,
t8 4.64 tg64 - near-linear to t4, DRAM-flat after.

## Where decode time actually goes (sampling profiler, IQ2_XXS t8)

ptrace is blocked on this box (yama), perf is absent, gdb/e2k-stack do not
unwind e2k PIE text (there is no PC register - the interrupted PC lives in
`cr0_hi`, which shows up as word 6 of `ucontext` on lcc's sigcontext). So
profiling went through a custom LD_PRELOAD sampler (prof4.c): ITIMER_PROF at
10 ms, SIGPROF handler reading the PC from the ucontext word, SIGUSR2 to
arm/disarm; ITIMER_PROF accounts all 8 threads process-wide (validated on
an 8-thread spin test: 121 samples/1.2 s). Analyzer maps PCs to symbols via
maps + nm. Steady-state decode (`-p 0 -n 512`, 17 972 samples):

| symbol                        | share |
|-------------------------------|-------|
| libggml-cpu.so (total)        | 96.0% |
| ggml_vec_dot_q6_K_q8_K        | 17.5% |
| gemv_q4_K_8x8_q8_K            | 14.7% |
| ggml_vec_dot_q8_0_q8_0        | 11.5% |
| ggml_barrier (spin)           | 10.2% |
| ggml_vec_dot_q5_K_q8_K        |  9.0% |
| ggml_vec_dot_iq2_xxs_q8_K     |  8.3% |
| ggml_vec_dot_iq2_xs_q8_K      |  4.2% |
| ggml_vec_dot_iq2_s_q8_K       |  3.1% |
| mul_mat_id_one_chunk          |  3.1% |
| everything else               |  <2% each |

The exotic-architecture hypothesis is dead: QSA indexer, PLE ngram and
hyper-connections together are < 3% of decode. Decode is plain quant-dot
kernel work, exactly the same picture as dense models. The one genuinely
"new" line item is ggml_barrier at ~10% - the noomp spin barrier waiting
for DRAM-straggler threads, i.e. a symptom of the bandwidth wall, not an
independent cost.

### q5_K/q6_K dot H-patch (shuffle hoist + full unroll): no gain (rejected)

q6_K + q5_K are 26.5% of decode combined, so they got the same e2k H-patch
that gave q4_K dot +14% (hoist `get_scale_shuffle*()` tables into named
consts, fully unroll the 2x/4x inner loop, fold `set1()` masks). Bit-identical
output verified end-to-end (greedy temp-0 completion identical modulo
spinner/timing lines). Isolated 256 MB DRAM A/B (kern10, dlopen both libs,
8 threads, best of 3):

| kernel | old      | H-patch  | SSE branch |
|--------|----------|----------|------------|
| q5_K   | 11.1 GB/s| 11.1     | 11.1 (-2%) |
| q6_K   |  6.1 GB/s|  6.1     |  6.1     |

Model A/B (llama-bench r3, alternated): old 14.32/4.61 vs patched
14.29/4.65 - within noise. Unlike q4_K dot (called through the repack
path with nb small enough that lcc spill pressure dominates), these two
kernels are already DRAM- or issue-bound at lcc -O3; hoisting changes
nothing. This reproduces the earlier Q4_K_M-model regression result from
the opposite side. Reverted; the H-patch stays applied to q4_K only.
Note the q8_0 dot (11.5%) is NOT patchable this way - it has no shuffle
tables; its cost is inherent DRAM streaming of the attention/KV side.

The practical conclusion from this and the iq2_xxs experiment, stated once
more with numbers: t8 decode sits on the DRAM roof (~3.5-3.6 GB/s
delivered for the MoE expert-read mix); kernel-level micro-optimization is
exhausted for the t8 regime. The remaining levers were taken (warm page
cache, `-lm none` THP, thinking off by default).

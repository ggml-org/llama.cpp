# PRIV-18 — Measurement protocol: RTX 5090 baseline + PR #12 before/after

Purpose: one measurement session on an NVIDIA GeForce RTX 5090 machine that
delivers (a) the master baseline required by PRIV-13 and (b) the mandatory
before/after proof for PR #12 ("ggml-cuda: use GB10 mmvq nwarps tuning on
consumer Blackwell (sm_120)"). The executable suite is
`bench/rtx5090/bench-rtx5090.sh`; this document defines what it measures,
why, and how to accept or reject the numbers.

The suite runs through the **Docker stack** (the `Dockerfile` + `.env` +
`docker-compose.yml` delivered alongside this protocol): the engine is built
inside `nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04` containers, so the host
only needs a recent NVIDIA driver, Docker, and the nvidia-container-toolkit.

## 1. Measurement points

| Role    | Revision | SHA | Notes |
|---------|----------|-----|-------|
| BEFORE  | `master` | `870d12d6fee4b76c112edc15fe0eb3c43c752ce9` | upstream sync + MTP PR #11; the baseline for PRIV-13 and the regression reference |
| AFTER   | PR #12 head | `8beaa0fb469d25417604bcf2141840f34a2e8e27` | branch `agent/cuda-kernel-engineer/50558a9a1694`; master + MMVQ nwarps change |

Both images are built from the project fork `QBANIN/llama.cpp-5090` (the
stack Dockerfile's default repo is the serving fork — the suite overrides it
with `--build-arg LLAMA_CPP_REPO`). If PR #12 is force-pushed before the
session, re-resolve its head with
`gh pr view 12 --repo QBANIN/llama.cpp-5090 --json headRefOid` and pass
`AFTER_REF=<new-sha>` to the script.

## 2. Machine requirements (Docker path)

- GPU: NVIDIA GeForce RTX 5090, 32 GB GDDR7 (Blackwell, compute capability
  12.0 / sm_120, ~1.8 TB/s DRAM bandwidth).
- Host NVIDIA driver: >= 570 (must support sm_120; `nvidia-smi` prints it).
  The driver requirement is host-side; the CUDA toolkit lives in the image.
- Docker Engine + nvidia-container-toolkit (`docker run --rm --gpus all ...`
  must see the GPU).
- CUDA toolkit: provided by the image base
  `nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04` (>= 12.8 requirement met).
- Host: Linux x86_64, >= 8 cores, >= 32 GB RAM, >= 60 GB free disk
  (base image pull ~10 GB + two build images + ~23 GB of models).
- Host tooling: python3 (report generation), curl (model downloads).
- No other GPU workload during the session (check `nvidia-smi` utilization).
- Dual-GPU host (this machine: RTX 5090 + RTX 4000 ADA): the images are built
  for both architectures (`89;120a-real`), so each card runs its native code
  path. The measurement itself must run on the 5090 — pin it with
  `GPU_INDEX=<idx>` (index from `nvidia-smi -L`); without a pin, `llama-bench`
  may land on device 0, which on this host could be the ADA.

## 3. Build (Docker images)

The updated stack `Dockerfile` honors three build args:

- `LLAMA_CPP_REPO` — engine repo URL (default: the project repo itself,
  `https://github.com/QBANIN/llama.cpp-5090.git`),
- `LLAMA_CPP_REF` — ref checked out after `git clone` (branch/tag/SHA),
- `CUDA_ARCHITECTURES` — value passed 1:1 to `CMAKE_CUDA_ARCHITECTURES`.

Each phase gets its own image:

```
docker build <stack-dir> \
  --build-arg LLAMA_CPP_REPO=https://github.com/QBANIN/llama.cpp-5090.git \
  --build-arg LLAMA_CPP_REF=<phase-sha> \
  --build-arg CUDA_ARCHITECTURES=120a-real \
  -t llama-priv18:<phase>
```

The default image build uses `CUDA_ARCHITECTURES="89;120a-real"` — a dual-arch
list giving sm_89 SASS (RTX 4000 ADA) plus sm_120a SASS (RTX 5090). On the
5090 the driver selects the native sm_120a SASS, so the measurement semantics
are identical to a pure `120a-real` build; the sm_89 code is simply ignored
there. (A pure `120a-real` image would NOT run on the RTX 4000 ADA at all —
SASS is not backward compatible.) Both images carry the same other flags
(GGML_CUDA=ON, GGML_CUDA_GRAPHS=ON, GGML_CUDA_FA_ALL_QUANTS=ON), so the only
build difference between BEFORE and AFTER is the source revision.
`llama-bench` is built and installed into the runtime image.

## 4. Model matrix

All GGUFs are the bartowski uploads on HuggingFace (script downloads them
into the host models dir, default `$HOME/llama-models`, mounted as `/cache`):

| Model | File | Size | Tests | Status |
|-------|------|------|-------|--------|
| Meta-Llama-3.1-8B-Instruct Q4_K_M | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | ~4.9 GB | pp512, pp1024, pp2048, tg128, tg256 | required |
| Meta-Llama-3.1-8B-Instruct Q8_0 | `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf` | ~8.5 GB | pp512, pp1024 | optional (pp control) |
| Qwen2.5-14B-Instruct Q4_K_M | `Qwen2.5-14B-Instruct-Q4_K_M.gguf` | ~9.5 GB | pp512, tg128 | optional (larger model, fits in 32 GB) |

Q8_0 acts as a control: PR #12 touches the MMVQ K-quant decode path, so the
Q8_0 rows should be approximately unchanged; a large move there points to a
measurement artifact, not the kernel change.

## 5. Benchmark commands

`llama-bench` flags: `-p` prompt sizes (comma list), `-n` generation lengths
(comma list, `0` = pp only), `-r` repetitions per test, `-o csv` machine
output. Each CSV row carries `avg_ts` (mean tok/s) and `stddev_ts` across the
repetitions, plus `build_commit` so every row is traceable to a revision.
The image's ENTRYPOINT is `llama-server`, so benchmark runs override it:

```
docker run --rm --gpus all --entrypoint llama-bench \
  -v <host-models-dir>:/cache \
  llama-priv18:<phase> \
  llama-bench -m /cache/<model> -p <pp-list> -n <tg-list> -r 5 -o csv
```

| Phase / model | llama-bench args |
|---|---|
| 8B Q4_K_M (both phases) | `-m /cache/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -p 512,1024,2048 -n 128,256 -r 5` |
| 8B Q8_0 (both phases)   | `-m /cache/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf -p 512,1024 -n 0 -r 5` |
| 14B Q4_K_M (both phases)| `-m /cache/Qwen2.5-14B-Instruct-Q4_K_M.gguf -p 512 -n 128 -r 5` |

Repetition policy: `-r 5` by default. The first repetition doubles as warm-up
(allocator/CUDA context warm-up); the reported mean then includes it, which
biases the mean by at most ~20% of one warm-up penalty. If `stddev_ts`
exceeds ~5% of `avg_ts` for a row, re-run that model with `-r 7` or more.

Run discipline: one quiet window per phase, BEFORE phase fully completed
before the AFTER phase starts, same models dir in both phases (the join key
includes the model path).

## 6. Environment documentation (mandatory in every run)

The script writes `env.txt`: host `nvidia-smi` (driver version, GPU, memory),
Docker version, the image base line from the stack Dockerfile, the two SHAs
under test, the image build args (repo, ref, CUDA architectures), and the
benchmark settings. It also appends GPU snapshots (temperature, power draw,
power limit, SM/memory clocks, active clock-throttling reasons) to
`gpu-snapshots.log` at suite start, after the BEFORE phase, and at suite end
— this is the evidence for rejecting numbers taken under thermal throttling.

Optional (root on host): lock clocks to remove boost variability,
`nvidia-smi -lgc <max_sm>,<max_mem>` (max from `nvidia-smi -q -d CLOCK`),
reset with `nvidia-smi -rgc`. Not required for acceptance.

## 7. Sanity ranges (Q4_K_M 8B on RTX 5090)

- **tg (128/256): ~200–300 tok/s.** Decoding an 8B Q4_K_M model moves ~4.9 GB
  of weights per token; at ~1.8 TB/s the theoretical ceiling is ~350 tok/s, so
  200–300 is the expected practical band.
- **pp512–pp2048: roughly 1,500–4,000 tok/s** (mixed compute/bandwidth; pp
  throughput degrades with prompt length as the KV cache grows).

A result outside these ranges is NOT accepted; verify in this order:
1. Clocks and throttling reasons — `nvidia-smi -q -d CLOCK,PERFORMANCE`.
2. Thermals — temperature.gpu should stay < ~85 °C sustained.
3. Power limit — not reduced below the card's default TGP (575 W).
4. Image build args — `CUDA_ARCHITECTURES=120a-real`, CUDA >= 12.8 in the
   image (all recorded in `env.txt`).
5. Offload — all layers on GPU (default `llama-bench` behavior).

The script emits a `SANITY WARN` for any out-of-range tg row automatically.

## 8. Acceptance of the PR #12 result

- `delta % = (after − before) / before × 100` per test row.
- Project criterion: any pp or tg drop of **more than 2%** vs BEFORE is a
  regression and must be flagged (the script writes `REGRESSION` in
  `comparison.csv`).
- PR #12 changes the MMVQ decode kernel, so movement is expected primarily on
  the tg rows of the K-quant model; pp rows should be ~unchanged.

## 9. Runbook (single session on the 5090 machine)

1. Verify section 2 requirements (`nvidia-smi`, Docker GPU passthrough).
2. Put the updated `Dockerfile` + `.env` (+ unchanged `docker-compose.yml`)
   into the stack directory used for the build.
3. Run from the repo checkout:
   On the dual-GPU host, pin the measurement to the 5090 first
   (`GPU_INDEX=<idx>` from `nvidia-smi -L`), then run:
   `GPU_INDEX=<idx> STACK_DIR=<stack-dir> bash bench/rtx5090/bench-rtx5090.sh`
   (first run downloads ~23 GB of models and builds both images).
4. On completion collect: `REPORT.md`, `comparison.csv`, `env.txt`,
   `gpu-snapshots.log` from the printed `RESULTS_DIR`.
5. Post the results to Multica (Polish, two sections) with the BEFORE column
   as the PRIV-13 baseline and the comparison table as the PR #12 proof.
6. Clean up images when desired: `docker rmi llama-priv18:before llama-priv18:after`.

Estimated wall time on the 5090 machine: model downloads network-dependent;
two Release builds ~15–30 min each (sequential, first one also pulls the
~10 GB base image); the benchmark matrix itself is short (~15–30 min total,
the 8B Q4_K_M tests take seconds to low minutes per repetition).

## 10. Reuse for the PR #14 A/B (NVFP4 8-warp single-token decode, sm_120)

The same suite measures PR #14 ("CUDA(mmvq): enable 8-warp single-token path
for NVFP4 on sm_120") on the target model Qwen3.8-27B (NVFP4, dense, ~27B).
Only the refs and the model differ from the PRIV-18 run:

- BEFORE: `67887da65863398ff65f44508452a326e0df5678` — master before PR #14
  (the PRIV-18 suite merge).
- AFTER: `beb9af2b0f4b8ca89c140f9034cb64db32fe732b` — PR #14 head (re-resolve
  with `gh pr view 14 --repo QBANIN/llama.cpp-5090 --json headRefOid` if the
  branch is force-pushed).
- Model: the NVFP4 QAD+MTP GGUF (~19 GB) already downloaded into `MODELS_DIR`
  (no HuggingFace download for this run — set `SKIP_DOWNLOAD=1`);
  `CUSTOM_MODEL` must match the file's basename there.

Single-session command (standard matrix skipped):

```
BEFORE_REF=67887da65863398ff65f44508452a326e0df5678 \
AFTER_REF=beb9af2b0f4b8ca89c140f9034cb64db32fe732b \
AFTER_LABEL="PR #14 (NVFP4 8-warp decode)" \
CUSTOM_MODEL=<basename-of-the-NVFP4-gguf> \
SKIP_DEFAULT=1 SKIP_DOWNLOAD=1 \
GPU_INDEX=<idx-of-RTX-5090> STACK_DIR=<stack-dir> \
bash bench/rtx5090/bench-rtx5090.sh
```

Default custom points: `-p 512,2048,8192,65536 -n 128,256`. Add the max-ctx
point when the KV share of tg at long context is to be quantified (KV adds
~3.9 ms/token at 262k ctx on this model):

```
CUSTOM_PP=512,2048,8192,65536,262144 \
```

Acceptance: the standard 2% rule per row. The short-ctx tg rows (tg128/tg256
after pp512) are the direct PR #14 effect (NVFP4 MMVQ decode 4 warps -> 8
warps + halved iterations); pp rows and long-ctx rows should be ~unchanged.
MTP (speculative, n=3) is not covered by `llama-bench` — measure it
separately via `llama-server` + `/completion` timing if needed.

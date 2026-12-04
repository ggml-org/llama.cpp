#!/usr/bin/env bash
# PRIV-18 — RTX 5090 measurement suite (Docker-stack edition).
#
# Measures the pp/tg benchmark matrix on an NVIDIA GeForce RTX 5090
# (Blackwell, sm_120) against two revisions of QBANIN/llama.cpp-5090, built
# through the user's llama.cpp Docker stack (a directory containing the
# updated Dockerfile), and produces before/after tables (Markdown + CSV):
#
#   BEFORE = master baseline (unblocks PRIV-13)
#   AFTER  = PR #12 head (MMVQ nwarps tuning on sm_120)
#
# The stack directory's Dockerfile must honor three build args (see the
# updated Dockerfile delivered with this suite):
#   LLAMA_CPP_REPO       engine repo URL
#   LLAMA_CPP_REF        ref to checkout after clone (branch/tag/SHA)
#   CUDA_ARCHITECTURES   value passed to CMAKE_CUDA_ARCHITECTURES
# and must build + install the llama-bench binary into the runtime image.
#
# Usage:
#   STACK_DIR=/path/to/stack-dir bash bench/rtx5090/bench-rtx5090.sh
#
# Tunables (environment variables):
#   STACK_DIR=<path>       directory containing the Dockerfile (default: ".")
#   BEFORE_REF=<git-ref>   revision for the "before" image (default: master baseline SHA)
#   AFTER_REF=<git-ref>    revision for the "after" image  (default: PR #12 head SHA)
#   MODELS_DIR=<path>      host directory with the GGUF files (default: $HOME/llama-models);
#                          mounted into the container as /cache
#   REPEATS=<n>            llama-bench repetitions per test (default: 5)
#   CUDA_ARCHITECTURES     value passed to the image builds (default: 89;120a-real =
#                          RTX 4000 ADA sm_89 + RTX 5090 sm_120a in one image)
#   GPU_INDEX=<i>          pin docker to one host GPU index from 'nvidia-smi -L'
#                          (default: all GPUs visible; required for a valid measurement
#                          on dual-GPU hosts — pick the RTX 5090)
#   IMAGE_TAG=<name>       image name for before/after (default: llama-priv18)
#   SKIP_Q8=1              skip the optional Q8_0 pp runs
#   SKIP_LARGE=1           skip the optional 14B model runs
#   SKIP_DOWNLOAD=1        models already present in MODELS_DIR
#   CUSTOM_MODEL=<name>  bench a GGUF already in MODELS_DIR (no download) using the
#                          CUSTOM_PP/CUSTOM_TG points; file is checked in preflight
#   CUSTOM_PP=<list>     llama-bench -p list for CUSTOM_MODEL (default: 512,2048,8192,65536)
#   CUSTOM_TG=<list>     llama-bench -n list for CUSTOM_MODEL (default: 128,256)
#   SKIP_DEFAULT=1       skip the standard model matrix (Llama-3.1-8B / Q8_0 / 14B)
#   AFTER_LABEL=<text>   report label for the AFTER phase (default: "PR #12")
#   RESULTS_DIR=<path>     output directory (default: <script dir>/results/<timestamp>)
#
# Host requirements: Linux, NVIDIA driver new enough for sm_120 (>= 570),
# Docker + nvidia-container-toolkit, python3, curl. The CUDA toolkit ships
# inside the container image (nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04).
# See PRIV-18-protocol.md section 2.

set -euo pipefail

# ---------------------------------------------------------------------------
# Fixed measurement points (PRIV-18 acceptance criteria)
# ---------------------------------------------------------------------------
LLAMA_CPP_REPO="https://github.com/QBANIN/llama.cpp-5090.git"
BEFORE_REF="${BEFORE_REF:-870d12d6fee4b76c112edc15fe0eb3c43c752ce9}"  # master (upstream sync + MTP PR #11)
AFTER_REF="${AFTER_REF:-8beaa0fb469d25417604bcf2141840f34a2e8e27}"     # PR #12 head

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/results/$(date -u +%Y%m%d-%H%M%S)}"
STACK_DIR="${STACK_DIR:-.}"
MODELS_DIR="${MODELS_DIR:-$HOME/llama-models}"
REPEATS="${REPEATS:-5}"
# Dual-arch list: sm_89 SASS for the RTX 4000 ADA + sm_120a SASS for the RTX 5090.
# On the 5090 the driver picks the native sm_120a SASS, so the measurement
# semantics are identical to a pure 120a-real build.
CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-89;120a-real}"
GPU_INDEX="${GPU_INDEX:-}"
IMAGE_TAG="${IMAGE_TAG:-llama-priv18}"
AFTER_LABEL="${AFTER_LABEL:-PR #12}"

mkdir -p "$RESULTS_DIR" "$MODELS_DIR"

log()  { printf '\n\033[1;36m[priv18]\033[0m %s\n' "$*" >&2; }
warn() { printf '\n\033[1;33m[priv18] WARN:\033[0m %s\n' "$*" >&2; }

# ---------------------------------------------------------------------------
# Models (bartowski GGUFs on HuggingFace); the host dir is mounted as /cache
# ---------------------------------------------------------------------------
HF="https://huggingface.co"
MODEL_LLM31_8B_Q4_K_M="Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"   # required, ~4.9 GB
MODEL_LLM31_8B_Q8_0="Meta-Llama-3.1-8B-Instruct-Q8_0.gguf"       # optional (pp control), ~8.5 GB
MODEL_QWEN14B_Q4_K_M="Qwen2.5-14B-Instruct-Q4_K_M.gguf"          # optional (larger model), ~9.5 GB

download_model() { # $1=url $2=dest
  local url="$1" dest="$2"
  if [[ -f "$dest" ]]; then
    log "Model present, skipping download: $dest"
    return 0
  fi
  log "Downloading $(basename "$url")"
  curl -fL --retry 3 --retry-delay 10 -o "${dest}.part" "$url"
  mv "${dest}.part" "$dest"
}

# ---------------------------------------------------------------------------
# Environment documentation (mandatory per protocol section 6)
# ---------------------------------------------------------------------------
capture_env() {
  local f="$RESULTS_DIR/env.txt" base_image
  base_image="$(grep -m1 '^FROM ' "$STACK_DIR/Dockerfile" 2>/dev/null || echo 'unknown')"
  {
    echo "# PRIV-18 environment capture — $(date -u +%FT%TZ)"
    echo
    echo "## host system"
    uname -a
    lscpu 2>/dev/null | grep -Ei 'model name|^CPU\(s\)|thread|socket' || true
    free -h 2>/dev/null || true
    echo
    echo "## GPU / driver (host nvidia-smi — the driver version is the host-side requirement)"
    nvidia-smi || echo "nvidia-smi failed"
    echo
    echo "## container platform"
    docker --version || true
    docker info --format 'server={{.ServerVersion}} image={{.Driver}} cpus={{.NCPU}} ram={{.MemTotal}}' 2>/dev/null || true
    echo
    echo "## image base (from $STACK_DIR/Dockerfile)"
    echo "$base_image"
    echo
    echo "## revisions under test (both built from $LLAMA_CPP_REPO)"
    echo "BEFORE_REF=$BEFORE_REF"
    echo "AFTER_REF=$AFTER_REF"
    echo
    echo "## image build args"
    echo "LLAMA_CPP_REPO=$LLAMA_CPP_REPO"
    echo "CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES"
    echo "(plus the original Dockerfile cmake flags: Release, GGML_CUDA=ON, GGML_CUDA_GRAPHS=ON, GGML_CUDA_FA_ALL_QUANTS=ON)"
    echo
    echo "## benchmark settings"
    echo "REPEATS=$REPEATS MODELS_DIR=$MODELS_DIR IMAGE_TAG=$IMAGE_TAG GPU_INDEX=${GPU_INDEX:-all}"
  } > "$f"
  log "Environment documented in $f"
}

gpu_snapshot() { # $1=label $2=file
  {
    echo "== $1 @ $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=index,name,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv 2>/dev/null || true
    nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader 2>/dev/null || true
  } >> "$2"
}

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
preflight() {
  command -v docker    >/dev/null || { echo "[priv18] FATAL: docker not found." >&2; exit 1; }
  command -v nvidia-smi >/dev/null || { echo "[priv18] FATAL: nvidia-smi not found — host NVIDIA driver missing?" >&2; exit 1; }
  command -v python3   >/dev/null || { echo "[priv18] FATAL: python3 not found (report generation)." >&2; exit 1; }
  command -v curl      >/dev/null || { echo "[priv18] FATAL: curl not found." >&2; exit 1; }
  docker info >/dev/null 2>&1 || { echo "[priv18] FATAL: docker daemon not reachable." >&2; exit 1; }

  if [[ ! -f "$STACK_DIR/Dockerfile" ]]; then
    echo "[priv18] FATAL: no Dockerfile in STACK_DIR=$STACK_DIR — point STACK_DIR at the directory holding the (updated) Dockerfile." >&2
    exit 1
  fi

  local gpu
  gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  log "GPU: $gpu"
  if ! echo "$gpu" | grep -q "RTX 5090"; then
    warn "GPU is '$gpu', expected RTX 5090. Sanity ranges in the report apply to the RTX 5090."
  fi

  local gpu_count
  gpu_count="$(nvidia-smi -L 2>/dev/null | wc -l)"
  if [[ "$gpu_count" -gt 1 && -z "$GPU_INDEX" ]]; then
    warn "Multiple GPUs visible on the host:"
    nvidia-smi -L 2>/dev/null | sed 's/^/    /' >&2 || true
    warn "Set GPU_INDEX=<index of the RTX 5090> (from 'nvidia-smi -L') so the measurement runs on the 5090, not the other card."
  fi

  local free_gb
  free_gb="$(df -BG --output=avail "$RESULTS_DIR" | tail -1 | tr -dc '0-9')"
  if [[ -n "$free_gb" && "$free_gb" -lt 60 ]]; then
    warn "Only ${free_gb} GB free; the two images + base image pull + models need ~60 GB."
  fi

  if [[ -n "${CUSTOM_MODEL:-}" && ! -f "$MODELS_DIR/$CUSTOM_MODEL" ]]; then
    echo "[priv18] FATAL: CUSTOM_MODEL=$CUSTOM_MODEL not found in MODELS_DIR=$MODELS_DIR" >&2
    exit 1
  fi
}

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
build_image() { # $1=ref $2=tag-suffix
  log "Building image $IMAGE_TAG:$2  (repo=$LLAMA_CPP_REPO ref=$1 arch=$CUDA_ARCHITECTURES)"
  docker build "$STACK_DIR" \
    --build-arg "LLAMA_CPP_REPO=$LLAMA_CPP_REPO" \
    --build-arg "LLAMA_CPP_REF=$1" \
    --build-arg "CUDA_ARCHITECTURES=$CUDA_ARCHITECTURES" \
    -t "$IMAGE_TAG:$2"
}

# ---------------------------------------------------------------------------
# Benchmarks (llama-bench inside the image; models mounted from $MODELS_DIR as /cache)
# ---------------------------------------------------------------------------
bench_one() { # $1=tag-suffix $2=phase $3=model_basename $4=pp_list $5=tg_list
  local tag="$1" phase="$2" model="$3" pplist="$4" tglist="$5"
  local csv logf
  csv="$RESULTS_DIR/${phase}-${model%.gguf}.csv"
  logf="$RESULTS_DIR/${phase}-${model%.gguf}.log"
  log "[$phase] llama-bench ($IMAGE_TAG:$tag): $model  -p $pplist -n $tglist -r $REPEATS"
  local -a gpus_args
  if [[ -n "$GPU_INDEX" ]]; then
    gpus_args=(--gpus "device=$GPU_INDEX")
  else
    gpus_args=(--gpus all)
  fi
  docker run --rm "${gpus_args[@]}" \
    --entrypoint llama-bench \
    -v "$MODELS_DIR:/cache" \
    "$IMAGE_TAG:$tag" \
    llama-bench -m "/cache/$model" -p "$pplist" -n "$tglist" -r "$REPEATS" -o csv \
    > "$csv" 2> "$logf" || {
    warn "llama-bench failed for $model ($phase) — see $logf"
    return 1
  }
}

run_suite() { # $1=tag-suffix $2=phase
  local tag="$1" phase="$2"
  # Standard matrix (PRIV-18 acceptance criteria)
  if [[ "${SKIP_DEFAULT:-0}" != "1" ]]; then
    # Required: Llama-3.1-8B-Instruct Q4_K_M — full matrix (pp512/1024/2048, tg128/256)
    bench_one "$tag" "$phase" "$MODEL_LLM31_8B_Q4_K_M" "512,1024,2048" "128,256"
    # Optional: Q8_0 as pp control (PR #12 touches the MMVQ K-quant path, Q8_0 should be ~unchanged)
    if [[ "${SKIP_Q8:-0}" != "1" ]]; then
      bench_one "$tag" "$phase" "$MODEL_LLM31_8B_Q8_0" "512,1024" "0" || true
    fi
    # Optional: larger model that fits in 32 GB
    if [[ "${SKIP_LARGE:-0}" != "1" ]]; then
      bench_one "$tag" "$phase" "$MODEL_QWEN14B_Q4_K_M" "512" "128" || true
    fi
  fi

  # Custom model (e.g. NVFP4 A/B runs): already present in MODELS_DIR, no download
  if [[ -n "${CUSTOM_MODEL:-}" ]]; then
    bench_one "$tag" "$phase" "$CUSTOM_MODEL" "${CUSTOM_PP:-512,2048,8192,65536}" "${CUSTOM_TG:-128,256}"
  fi
}

# ---------------------------------------------------------------------------
# Report generation (python3: robust CSV parsing)
# ---------------------------------------------------------------------------
concat_phase_csv() { # $1=phase -> $RESULTS_DIR/$1-all.csv (single header)
  local phase="$1" first=1 f out="$RESULTS_DIR/${phase}-all.csv"
  : > "$out"
  for f in "$RESULTS_DIR/${phase}"-*.csv; do
    [[ -e "$f" ]] || continue
    [[ "$f" == "$out" ]] && continue
    if [[ "$first" -eq 1 ]]; then
      cat "$f" >> "$out"
      first=0
    else
      tail -n +2 "$f" >> "$out"
    fi
  done
}

generate_report() {
  python3 - "$RESULTS_DIR" "$BEFORE_REF" "$AFTER_REF" "$REPEATS" "$AFTER_LABEL" <<'PYEOF'
import csv, sys, datetime

results_dir, before_ref, after_ref, repeats, after_label = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]

def load(path):
    rows = {}
    try:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["model_filename"], r["n_prompt"], r["n_gen"])
                rows[key] = r
    except FileNotFoundError:
        pass
    return rows

def test_label(r):
    np_, ng = r["n_prompt"], r["n_gen"]
    return f"pp{np_}" if int(ng) == 0 else f"tg{ng}"

before = load(f"{results_dir}/before-all.csv")
after = load(f"{results_dir}/after-all.csv")

def short_model(p):
    name = p.rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".gguf") else name

# --- sanity check (protocol section 7): Q4_K_M 8B tg on RTX 5090 ~ 200-300 tok/s
sanity_warnings = []
for phase_name, rows in (("before", before), ("after", after)):
    for key, r in rows.items():
        if "Q4_K_M" in short_model(key[0]) and "8B" in short_model(key[0]) and int(r["n_gen"]) in (128, 256):
            ts = float(r["avg_ts"])
            if not (200.0 <= ts <= 300.0):
                sanity_warnings.append(
                    f"{phase_name}: {short_model(key[0])} {test_label(r)} = {ts:.1f} tok/s — "
                    f"outside expected 200-300 tok/s. Verify clocks/throttling (nvidia-smi -q -d CLOCK,PERFORMANCE), "
                    f"thermals, power limit, and image build args (120a-real, CUDA >= 12.8) before accepting the run."
                )

# --- comparison table
comp_rows = []
for key, rb in before.items():
    ra = after.get(key)
    if not ra:
        continue
    b, a = float(rb["avg_ts"]), float(ra["avg_ts"])
    delta = (a - b) / b * 100 if b > 0 else 0.0
    flag = "REGRESSION" if delta < -2.0 else "ok"
    comp_rows.append({
        "model": short_model(key[0]),
        "test": test_label(rb),
        "before": b,
        "before_std": float(rb["stddev_ts"]),
        "after": a,
        "after_std": float(ra["stddev_ts"]),
        "delta_pct": delta,
        "flag": flag,
    })
comp_rows.sort(key=lambda x: (x["model"], x["test"]))

with open(f"{results_dir}/comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "test", "before_tok_s", "before_std", "after_tok_s", "after_std", "delta_pct", "flag"])
    for c in comp_rows:
        w.writerow([c["model"], c["test"], f"{c['before']:.2f}", f"{c['before_std']:.2f}",
                    f"{c['after']:.2f}", f"{c['after_std']:.2f}", f"{c['delta_pct']:.2f}", c["flag"]])

# --- REPORT.md
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
md = []
md.append("# PRIV-18 — RTX 5090 pp/tg report")
md.append("")
md.append(f"- Date: {now}")
md.append(f"- BEFORE (baseline): `{before_ref}`")
md.append(f"- AFTER ({after_label}): `{after_ref}`")
md.append(f"- Repetitions per test: {repeats} (llama-bench reports avg +/- stddev across repeats; the first repeat also acts as warm-up)")
md.append("- Regression rule: any pp or tg drop of more than 2% vs BEFORE is flagged (project criterion).")
md.append("")
md.append("## Environment")
md.append("")
md.append("See `env.txt` (host driver, GPU, container platform, image base, build args, both SHAs) and `gpu-snapshots.log` (temp/power/clocks at start and end of each phase).")
md.append("")

def phase_table(rows):
    out = ["| model | test | avg tok/s | stddev tok/s |", "|---|---|---:|---:|"]
    items = sorted(rows.values(), key=lambda r: (short_model(r["model_filename"]), test_label(r)))
    for r in items:
        out.append(f"| {short_model(r['model_filename'])} | {test_label(r)} | {float(r['avg_ts']):.1f} | {float(r['stddev_ts']):.1f} |")
    return out

md.append(f"## BEFORE — master @ `{before_ref[:10]}`")
md.append("")
md.extend(phase_table(before) if before else ["(no before data)"])
md.append("")
md.append(f"## AFTER — {after_label} @ `{after_ref[:10]}`")
md.append("")
md.extend(phase_table(after) if after else ["(no after data)"])
md.append("")
md.append("## Before/after comparison")
md.append("")
md.append("| model | test | before t/s | after t/s | delta % | flag |")
md.append("|---|---|---:|---:|---:|---|")
for c in comp_rows:
    md.append(f"| {c['model']} | {c['test']} | {c['before']:.1f} | {c['after']:.1f} | {c['delta_pct']:+.2f}% | {c['flag']} |")
md.append("")
if sanity_warnings:
    md.append("## Sanity warnings")
    md.append("")
    for s in sanity_warnings:
        md.append(f"- {s}")
    md.append("")

with open(f"{results_dir}/REPORT.md", "w") as f:
    f.write("\n".join(md))

print(f"[priv18] REPORT.md and comparison.csv written to {results_dir}")
for s in sanity_warnings:
    print(f"[priv18] SANITY WARN: {s}", file=sys.stderr)
PYEOF
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  log "PRIV-18 RTX 5090 measurement suite (Docker stack)"
  log "BEFORE=$BEFORE_REF"
  log "AFTER =$AFTER_REF"
  log "STACK_DIR=$STACK_DIR"
  log "RESULTS_DIR=$RESULTS_DIR"

  preflight
  capture_env
  gpu_snapshot "suite start" "$RESULTS_DIR/gpu-snapshots.log"

  log "Downloading models into $MODELS_DIR ..."
  if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
    download_model "$HF/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/$MODEL_LLM31_8B_Q4_K_M" "$MODELS_DIR/$MODEL_LLM31_8B_Q4_K_M"
    if [[ "${SKIP_Q8:-0}" != "1" ]]; then
      download_model "$HF/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/$MODEL_LLM31_8B_Q8_0" "$MODELS_DIR/$MODEL_LLM31_8B_Q8_0"
    fi
    if [[ "${SKIP_LARGE:-0}" != "1" ]]; then
      download_model "$HF/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/$MODEL_QWEN14B_Q4_K_M" "$MODELS_DIR/$MODEL_QWEN14B_Q4_K_M"
    fi
  fi

  # ---- Phase 1: BEFORE (baseline) ----
  build_image "$BEFORE_REF" "before"
  run_suite "before" "before"
  gpu_snapshot "after BEFORE phase" "$RESULTS_DIR/gpu-snapshots.log"

  # ---- Phase 2: AFTER (PR #12) ----
  build_image "$AFTER_REF" "after"
  run_suite "after" "after"
  gpu_snapshot "suite end" "$RESULTS_DIR/gpu-snapshots.log"

  concat_phase_csv "before"
  concat_phase_csv "after"
  generate_report

  cat "$RESULTS_DIR/REPORT.md"

  log "Done. Results in: $RESULTS_DIR"
  log "Files: REPORT.md, comparison.csv, before-all.csv, after-all.csv, env.txt, gpu-snapshots.log, per-model CSVs + logs"
  log "Images kept for re-runs: $IMAGE_TAG:before, $IMAGE_TAG:after (remove with 'docker rmi' when done)"
}

main "$@"

<#
.SYNOPSIS
  Reproduce the whole benchmark suite from a clean checkout.

.DESCRIPTION
  Stages: environment -> build -> models -> corpus -> STREAM -> llama-bench
  suites -> memory -> perplexity -> analysis -> correctness check.

  -Quick runs a small subset (one quant, three thread counts) to prove the
  pipeline works in a few minutes; the full run takes roughly 40 minutes.

.EXAMPLE
  .\run_all.ps1 -Quick
  .\run_all.ps1
#>
param(
    [switch]$Quick,
    [switch]$SkipBuild,
    [switch]$SkipModels,
    [string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf'
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $root '..\..')).Path
$modelsDir = Join-Path $repo '..\models'
$rawDir = Join-Path $root '..\results\raw'
New-Item -ItemType Directory -Force $rawDir | Out-Null
$sw = [Diagnostics.Stopwatch]::StartNew()

function Step($name) {
    Write-Host ("`n=== {0}  (t={1:N0}s) ===" -f $name, $sw.Elapsed.TotalSeconds)
}

$ps = 'powershell -NoProfile -ExecutionPolicy Bypass -File'

Step 'environment'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'env.ps1') | Out-Null

if (-not $SkipBuild) {
    Step 'build'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'build.ps1') -Targets llama-bench, llama-cli
}

if (-not $SkipModels) {
    Step 'models'
    python (Join-Path $root 'fetch_models.py') $Model
}

Step 'corpus'
python (Join-Path $root 'make_corpus.py') | Out-Host

Step 'bandwidth'
$bwArgs = if ($Quick) { @('-OutDir', (Join-Path $env:TEMP 'bench-qwen3-bw')) } else { @() }
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'bandwidth.ps1') @bwArgs | Out-Host

if ($Quick) {
    Step 'bench (quick)'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'run_bench.ps1') -Model $Model -Tag 'quick-t1'  -Threads 1 -P 256 -N 32 -R 1 | Out-Null
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'run_bench.ps1') -Model $Model -Tag 'quick-t8'  -Threads 8 -P 256 -N 32 -R 1 | Out-Null
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'run_bench.ps1') -Model $Model -Tag 'quick-t28' -Threads 28 -P 256 -N 32 -R 1 | Out-Null

    Step 'memory (quick)'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'mem.ps1') -Models $Model -Tag 'quick-m2048' -Ctx 2048 | Out-Null

    Step 'correctness'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'verify_outputs.ps1') -Model $Model | Out-Host

    Write-Host ("`n[run_all] quick pipeline OK in {0:N0}s" -f $sw.Elapsed.TotalSeconds)
    exit 0
}

Step 'bench: quant sweep (D2)'
foreach ($q in 'Q2_K', 'Q3_K_M', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0') {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'run_bench.ps1') -Model "Qwen3-0.6B-$q.gguf" -Tag "d2-$q" -Threads 28 -P 512 -N 128 -R 5 | Out-Null
}

Step 'bench: thread sweep (D3)'

& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'd3_run.ps1') -Model $Model | Out-Null

Step 'bench: KV and batch (D4)'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'd4_run.ps1') -Model $Model | Out-Null
foreach ($c in 512, 2048, 8192) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'mem.ps1') -Models $Model -Tag "d4-m${c}f16" -Ctx $c | Out-Null
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'mem.ps1') -Models $Model -Tag "d4-m${c}q8" -Ctx $c -Ctk q8_0 -Ctv q8_0 -Fa | Out-Null
}

Step 'bench: build variants and server (D5)'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'run_bench.ps1') -Model $Model -Tag 'd5-native-t8' -Threads 8 -P 512 -N 128 -R 3 | Out-Null
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'd5_server.ps1') -Model $Model | Out-Null

Step 'perplexity (D2)'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'run_ppl.ps1') | Out-Null

Step 'memory (D2)'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'mem.ps1') | Out-Null

Step 'correctness'
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'verify_outputs.ps1') -Model $Model | Out-Host

Step 'analysis'
python (Join-Path $root 'analyze.py') | Out-Host
python (Join-Path $root 'analyze3.py') | Out-Host
python (Join-Path $root 'analyze4.py') | Out-Host
python (Join-Path $root 'analyze5.py') | Out-Host
python (Join-Path $root 'summarize.py') | Out-Host

Write-Host ("`n[run_all] done in {0:N0}s" -f $sw.Elapsed.TotalSeconds)



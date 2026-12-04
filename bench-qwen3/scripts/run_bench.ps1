<#
.SYNOPSIS
  Run llama-bench for one or more configurations and store raw CSV plus
  process peak working set (RSS) per run.

.DESCRIPTION
  Every run produces:
    results/raw/<tag>.csv          llama-bench output (-o csv)
    results/raw/<tag>.rss.json     peak working set of the bench process
    results/raw/<tag>.cmd.txt      exact command line (reproducibility)

.PARAMETER Model
  Model file name under models/ (or absolute path).

.PARAMETER Threads
  Thread counts to test, e.g. -Threads 4,8,28.

.PARAMETER P
  Prompt token counts for prefill test (default 512).

.PARAMETER N
  Generated token counts for decode test (default 128).

.PARAMETER R
  Repetitions per test (default 5).

.PARAMETER Ctx
  Context size passed with -c (default: llama-bench default 4096).

.PARAMETER Extra
  Extra arguments passed verbatim to llama-bench, e.g. "-ctk q8_0 -ctv q8_0".

.EXAMPLE
  .\run_bench.ps1 -Tag d1-baseline -Threads 28 -R 5
  .\run_bench.ps1 -Tag d1-thread-scan -Threads 1,4,8,14,20,28 -P 512 -N 64 -R 3
#>
param(
    [string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf',
    [int[]]$Threads = @(28),
    [int[]]$P = @(512),
    [int[]]$N = @(128),
    [int]$R = 5,
    [int]$Ctx = 0,
    [string]$Tag = '',
    [string[]]$Extra = @(),
    [string]$BuildDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build' }
$bin = Join-Path $BuildDir 'bin\Release\llama-bench.exe'
if (-not (Test-Path $bin)) { throw "llama-bench.exe not found: $bin (run build.ps1)" }

if (-not [System.IO.Path]::IsPathRooted($Model)) {
    $Model = Join-Path (Join-Path $repo '..\models') $Model
}
if (-not (Test-Path $Model)) { throw "model not found: $Model (run fetch_models.py)" }

if (-not $Tag) { $Tag = 'bench-' + (Get-Date -Format 'yyyyMMdd-HHmmss') }

$rawDir = Join-Path $PSScriptRoot '..\results\raw'
New-Item -ItemType Directory -Force $rawDir | Out-Null
$outCsv = Join-Path $rawDir "$Tag.csv"
$cmdTxt = Join-Path $rawDir "$Tag.cmd.txt"
$rssJson = Join-Path $rawDir "$Tag.rss.json"
$errTxt = Join-Path $rawDir "$Tag.stderr.txt"

$benchArgs = @('-m', "`"$Model`"", '-p', ($P -join ','), '-n', ($N -join ','), '-t', ($Threads -join ','), '-r', $R, '-o', 'csv')
if ($Ctx -gt 0) { $benchArgs += @('-c', $Ctx) }
if ($Extra.Count -gt 0) { $benchArgs += $Extra }

("llama-bench.exe " + ($benchArgs -join ' ')) | Set-Content -Encoding ascii $cmdTxt

$proc = Start-Process -FilePath $bin -ArgumentList ($benchArgs -join ' ') -NoNewWindow -PassThru `
    -RedirectStandardOutput $outCsv -RedirectStandardError $errTxt -WorkingDirectory (Split-Path $Model)

$peak = 0L
while (-not $proc.HasExited) {
    try {
        $proc.Refresh()
        if ($proc.WorkingSet64 -gt $peak) { $peak = $proc.WorkingSet64 }
    } catch { }
    Start-Sleep -Milliseconds 100
}
$proc.WaitForExit()
$exitCode = $proc.ExitCode
if ($null -eq $exitCode) { $exitCode = 0 }

if ($exitCode -ne 0) {
    Get-Content $errTxt -ErrorAction SilentlyContinue | Select-Object -Last 20
    throw "llama-bench failed (exit $exitCode)"
}

@{ tag = $Tag; peak_working_set_bytes = $peak; peak_working_set_mib = [math]::Round($peak / 1MB, 1); exit_code = $exitCode } |
    ConvertTo-Json | Set-Content -Encoding ascii $rssJson

Get-Content $outCsv
Write-Host ("[bench] peak RSS = {0:N0} MiB" -f ($peak / 1MB))
Write-Host "[bench] csv     = $outCsv"

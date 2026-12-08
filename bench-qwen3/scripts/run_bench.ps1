<#
.SYNOPSIS
  Run llama-bench for one configuration and store the raw CSV.

.DESCRIPTION
  Output: results/raw/<tag>.csv  (llama-bench -o csv, untouched)
  A stderr log is kept only when the run produced warnings or errors.

.PARAMETER Model
  Model file name under models/ (or absolute path).

.PARAMETER Threads
  Thread counts to test, e.g. -Threads 8 or -Threads 1,4,8.

.PARAMETER P
  Prompt token counts for prefill test (default 512).

.PARAMETER N
  Generated token counts for decode test (default 128).

.PARAMETER R
  Repetitions per test (default 5).

.PARAMETER Extra
  Extra arguments passed verbatim to llama-bench, e.g. "-ctk q8_0 -fa on".

.EXAMPLE
  .\run_bench.ps1 -Tag d1-baseline -Threads 8 -R 5
  .\run_bench.ps1 -Tag d4-kv-q8 -Threads 8 -R 3 -Extra @('-ctk','q8_0','-ctv','q8_0','-fa','on')
#>
param(
    [string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf',
    [int[]]$Threads = @(8),
    [int[]]$P = @(512),
    [int[]]$N = @(128),
    [int]$R = 5,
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
$errTxt = Join-Path $env:TEMP "bench-$Tag.stderr.txt"

$benchArgs = @('-m', "`"$Model`"", '-p', ($P -join ','), '-n', ($N -join ','), '-t', ($Threads -join ','), '-r', $R, '-o', 'csv')
if ($Extra.Count -gt 0) { $benchArgs += $Extra }

$proc = Start-Process -FilePath $bin -ArgumentList ($benchArgs -join ' ') -NoNewWindow -PassThru `
    -RedirectStandardOutput $outCsv -RedirectStandardError $errTxt -WorkingDirectory (Split-Path $Model)
$proc.WaitForExit()

$exitCode = $proc.ExitCode
if ($null -eq $exitCode) { $exitCode = 0 }
if ($exitCode -ne 0) {
    Get-Content $errTxt -ErrorAction SilentlyContinue | Select-Object -Last 20
    throw "llama-bench failed (exit $exitCode)"
}
if ((Get-Item $errTxt -ErrorAction SilentlyContinue).Length -gt 0) {
    Copy-Item $errTxt (Join-Path $rawDir "$Tag.stderr.txt") -Force
}
Remove-Item $errTxt -Force -ErrorAction SilentlyContinue
Get-Content $outCsv
Write-Host "[bench] csv = $outCsv"



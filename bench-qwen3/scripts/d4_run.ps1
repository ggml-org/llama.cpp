<#
.SYNOPSIS
  D4: KV cache type, context depth and batch size experiments.

.DESCRIPTION
  llama-bench has no -c; context is controlled with -d (depth already in KV).
  q8_0 KV requires flash attention, so those runs pass -fa on.

.EXAMPLE
  .\d4_run.ps1
#>
param([string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf')

$ErrorActionPreference = 'Stop'
$rb = Join-Path $PSScriptRoot 'run_bench.ps1'
$common = @{ P = @(512); N = @(128); R = 3; Threads = @(8) }

Write-Host '=== KV type x depth ==='
foreach ($d in 0, 2048, 8192) {
    & $rb -Model $Model -Tag "d4-kv-f16-d$d" @common -Extra @('-d', "$d") | Out-Null
    Write-Host "done f16 d=$d"
    & $rb -Model $Model -Tag "d4-kv-q8-d$d" @common -Extra @('-ctk', 'q8_0', '-ctv', 'q8_0', '-fa', 'on', '-d', "$d") | Out-Null
    Write-Host "done q8_0 d=$d"
}

Write-Host '=== batch size ==='
& $rb -Model $Model -Tag 'd4-b2048-ub512' @common -Extra @('-b', '2048', '-ub', '512') | Out-Null
& $rb -Model $Model -Tag 'd4-b512-ub512' @common -Extra @('-b', '512', '-ub', '512') | Out-Null
& $rb -Model $Model -Tag 'd4-b4096-ub1024' @common -Extra @('-b', '4096', '-ub', '1024') | Out-Null
& $rb -Model $Model -Tag 'd4-b2048-ub128' @common -Extra @('-b', '2048', '-ub', '128') | Out-Null
Write-Host '=== done ==='


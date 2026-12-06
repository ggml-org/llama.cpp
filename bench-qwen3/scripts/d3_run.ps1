<#
.SYNOPSIS
  D3: thread scaling sweep and P/E core affinity experiments.

.DESCRIPTION
  CPU topology on this machine (Intel i7-14700HX, 8 P + 12 E):
    logical 0-15  = P cores  (8 cores, 2 SMT threads each)
    logical 16-27 = E cores  (12 cores, 1 thread each)
  Masks: P primary 0x5555, all P 0xFFFF, all E 0x0FFF0000.

.EXAMPLE
  .\d3_run.ps1
#>
param([string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf')

$ErrorActionPreference = 'Stop'
$rb = Join-Path $PSScriptRoot 'run_bench.ps1'

Write-Host '=== thread sweep ==='
foreach ($t in 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28) {
    & $rb -Model $Model -Tag "d3-t$t" -Threads $t -P 512 -N 128 -R 3 | Out-Null
    Write-Host "done t=$t"
}

Write-Host '=== affinity ==='
& $rb -Model $Model -Tag 'd3-p8' -Threads 8 -P 512 -N 128 -R 3 -Extra @('-C', '0x5555') | Out-Null
& $rb -Model $Model -Tag 'd3-p8-strict' -Threads 8 -P 512 -N 128 -R 3 -Extra @('-C', '0x5555', '--cpu-strict', '1') | Out-Null
& $rb -Model $Model -Tag 'd3-p16' -Threads 16 -P 512 -N 128 -R 3 -Extra @('-C', '0xFFFF') | Out-Null
& $rb -Model $Model -Tag 'd3-e12' -Threads 12 -P 512 -N 128 -R 3 -Extra @('-C', '0x0FFF0000') | Out-Null
& $rb -Model $Model -Tag 'd3-e8' -Threads 8 -P 512 -N 128 -R 3 -Extra @('-C', '0x0FFF0000') | Out-Null
Write-Host '=== done ==='

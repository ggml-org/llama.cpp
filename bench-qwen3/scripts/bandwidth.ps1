<#
.SYNOPSIS
  Compile and run the OpenMP STREAM microbenchmark, then store results.

.DESCRIPTION
  Measures copy and triad bandwidth for several thread counts.
  Output: results/bandwidth.jsonl (one JSON per thread count)
          results/bandwidth.json  (summary: max copy, max triad)

.EXAMPLE
  .\bandwidth.ps1
#>
param(
    [int]$ArrayMiB = 256,
    [int[]]$Threads = @(1, 4, 8, 14, 20, 28),
    [int]$Repeats = 10,
    [string]$OutDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$src = Join-Path $PSScriptRoot 'stream.cpp'
$outDir = if ($OutDir) { $OutDir } else { Join-Path $PSScriptRoot '..\results' }
New-Item -ItemType Directory -Force $outDir | Out-Null
$exe = Join-Path $env:TEMP 'bench-qwen3-stream.exe'

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath).Trim()
$vsdev = Join-Path $vs 'Common7\Tools\VsDevCmd.bat'
$clDir = Get-ChildItem (Join-Path $vs 'VC\Tools\MSVC') -Directory | Sort-Object Name | Select-Object -Last 1
$clExe = Join-Path $clDir.FullName 'bin\Hostx64\x64\cl.exe'

$cmdFile = Join-Path $env:TEMP 'bench-qwen3-stream-build.cmd'
@"
@echo off
call "$vsdev" -arch=x64 -host_arch=x64 >nul
"$clExe" /nologo /O2 /openmp /EHsc /std:c++17 "$src" /Fe:"$exe" /Fo:"$env:TEMP\bench-qwen3-stream.obj"
"@ | Set-Content -Encoding ascii $cmdFile
& cmd /c $cmdFile
if ($LASTEXITCODE -ne 0) { throw "compile failed" }

$lines = @()
$bestCopy = [double]0
$bestTriad = [double]0
foreach ($t in $Threads) {
    $json = & $exe $ArrayMiB $t $Repeats
    $lines += $json
    $o = $json | ConvertFrom-Json
    if ($o.copy_gbs -gt $bestCopy) { $bestCopy = $o.copy_gbs }
    if ($o.triad_gbs -gt $bestTriad) { $bestTriad = $o.triad_gbs }
    Write-Host ("[bw] threads={0,2}  copy={1,6:N2} GB/s  triad={2,6:N2} GB/s" -f $t, $o.copy_gbs, $o.triad_gbs)
}

$lines | Set-Content -Encoding ascii (Join-Path $outDir 'bandwidth.jsonl')
@{
    array_mib = $ArrayMiB
    best_copy_gbs = $bestCopy
    best_triad_gbs = $bestTriad
    threads_tested = $Threads
} | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $outDir 'bandwidth.json')

Write-Host ("[bw] peak copy={0:N2} GB/s  peak triad={1:N2} GB/s" -f $bestCopy, $bestTriad)



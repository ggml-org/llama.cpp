<#
.SYNOPSIS
  Measure resident memory of one model loaded with --no-mmap.

.DESCRIPTION
  --no-mmap makes llama.cpp read weights into allocated buffers, so peak
  working set is a stable "memory cost" number (weights + KV + compute buffer),
  unlike mmap where RSS depends on page cache.

  Output: results/raw/mem-<model>.json

.EXAMPLE
  .\mem.ps1
#>
param(
    [string[]]$Models = @(),
    [int]$Ctx = 2048,
    [string]$BuildDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build' }
$bin = Join-Path $BuildDir 'bin\Release\llama-cli.exe'
if (-not (Test-Path $bin)) { throw "llama-cli.exe not found: $bin" }

$modelsDir = Join-Path $repo '..\models'
if ($Models.Count -eq 0) {
    $Models = Get-ChildItem $modelsDir -Filter 'Qwen3-0.6B-*.gguf' | Sort-Object Name | Select-Object -ExpandProperty Name
}
$rawDir = Join-Path $PSScriptRoot '..\results\raw'
New-Item -ItemType Directory -Force $rawDir | Out-Null

foreach ($m in $Models) {
    $path = Join-Path $modelsDir $m
    if (-not (Test-Path $path)) { Write-Warning "skip missing $m"; continue }
    $tag = [System.IO.Path]::GetFileNameWithoutExtension($m)
    $out = Join-Path $rawDir "mem-$tag.out.txt"
    $err = Join-Path $rawDir "mem-$tag.err.txt"

    $p = Start-Process -FilePath $bin -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err `
        -ArgumentList @('-m', "`"$path`"", '-p', '"hi"', '-n', '4', '-c', $Ctx, '-t', '28', '--load-mode', 'none')

    $peak = [long]0
    while (-not $p.HasExited) {
        try {
            $p.Refresh()
            if ($p.WorkingSet64 -gt $peak) { $peak = $p.WorkingSet64 }
        } catch { }
        Start-Sleep -Milliseconds 20
    }
    $p.WaitForExit()

    $size = (Get-Item $path).Length
    @{
        model = $m
        model_bytes = $size
        peak_working_set_bytes = $peak
        peak_working_set_mib = [math]::Round($peak / 1MB, 1)
        ctx = $Ctx
        cmd = "llama-cli -m $m -p hi -n 4 -c $Ctx -t 28 --no-mmap"
    } | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $rawDir "mem-$tag.json")
    Write-Host ("[mem] {0,-28} model={1,7:N1} MiB  peak={2,7:N1} MiB" -f $m, ($size / 1MB), ($peak / 1MB))
}

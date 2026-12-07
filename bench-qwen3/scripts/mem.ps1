<#
.SYNOPSIS
  Measure resident memory of one model loaded with --load-mode none.

.DESCRIPTION
  --load-mode none makes llama.cpp allocate weights instead of mmap, so the
  peak working set is a stable "memory cost" number (weights + KV + buffers),
  unlike mmap where RSS depends on page cache.

  Output: results/raw/mem-<Tag>.json

.EXAMPLE
  .\mem.ps1 -Tag m2048 -Ctx 2048
  .\mem.ps1 -Tag m8192q8 -Ctx 8192 -Ctk q8_0 -Ctv q8_0 -Fa
#>
param(
    [string[]]$Models = @(),
    [int]$Ctx = 2048,
    [string]$Ctk = '',
    [string]$Ctv = '',
    [switch]$Fa,
    [string]$Tag = '',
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
    $modelTag = [System.IO.Path]::GetFileNameWithoutExtension($m)
    $outTag = if ($Tag) { $Tag } else { $modelTag }
    $out = Join-Path $rawDir "mem-$outTag.out.txt"
    $err = Join-Path $rawDir "mem-$outTag.err.txt"

    $cliArgs = @('-m', "`"$path`"", '-p', '"hi"', '-n', '4', '-c', $Ctx, '-t', '8', '--load-mode', 'none')
    if ($Ctk) { $cliArgs += @('-ctk', $Ctk) }
    if ($Ctv) { $cliArgs += @('-ctv', $Ctv) }
    if ($Fa) { $cliArgs += @('-fa', 'on') }

    $p = Start-Process -FilePath $bin -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err -ArgumentList $cliArgs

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
        ctx = $Ctx
        type_k = if ($Ctk) { $Ctk } else { 'f16' }
        type_v = if ($Ctv) { $Ctv } else { 'f16' }
        flash_attn = [bool]$Fa
        peak_working_set_bytes = $peak
        peak_working_set_mib = [math]::Round($peak / 1MB, 1)
    } | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $rawDir "mem-$outTag.json")
    Write-Host ("[mem] {0,-24} ctx={1,5} kv={2}/{3} peak={4,7:N1} MiB" -f $outTag, $Ctx, $(if($Ctk){$Ctk}else{'f16'}), $(if($Ctv){$Ctv}else{'f16'}), ($peak / 1MB))
}

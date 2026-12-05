<#
.SYNOPSIS
  Run llama-perplexity on every model in a list and store PPL per model.

.DESCRIPTION
  Output: results/raw/ppl-<model>.json
    { model, ppl, chunks, ctx, corpus_sha256, cmd }

.EXAMPLE
  .\run_ppl.ps1
#>
param(
    [string[]]$Models = @(),
    [int]$Chunks = 16,
    [int]$Ctx = 512,
    [string]$BuildDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build' }
$bin = Join-Path $BuildDir 'bin\Release\llama-perplexity.exe'
if (-not (Test-Path $bin)) { throw "llama-perplexity.exe not found: $bin (run build.ps1 -Targets llama-perplexity)" }

$corpus = Join-Path $PSScriptRoot '..\results\corpus\ppl-corpus.txt'
if (-not (Test-Path $corpus)) { throw "corpus missing: $corpus (run make_corpus.py)" }
$corpusHash = (Get-FileHash $corpus -Algorithm SHA256).Hash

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
    $out = Join-Path $rawDir "ppl-$tag.txt"
    $log = Join-Path $rawDir "ppl-$tag.stderr.txt"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $bin -ArgumentList @('-m', "`"$path`"", '-f', "`"$corpus`"", '-c', $Ctx, '--chunks', $Chunks, '-t', '28', '--no-warmup') `
        -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $log
    $p.WaitForExit()
    $sw.Stop()
    $text = (Get-Content $out -Raw -ErrorAction SilentlyContinue) + (Get-Content $log -Raw -ErrorAction SilentlyContinue)

    $m2 = [regex]::Match($text, 'Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)')
    if (-not $m2.Success) { Write-Warning "PPL not found for $m"; continue }
    $ppl = [double]$m2.Groups[1].Value
    @{
        model = $m; ppl = $ppl; ppl_sd = [double]$m2.Groups[2].Value; chunks = $Chunks; ctx = $Ctx
        corpus_sha256 = $corpusHash; seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        cmd = "llama-perplexity -m $m -f ppl-corpus.txt -c $Ctx --chunks $Chunks -t 28 --no-warmup"
    } | ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $rawDir "ppl-$tag.json")
    Write-Host ("[ppl] {0,-28} PPL={1:N4}  ({2:N1}s)" -f $m, $ppl, $sw.Elapsed.TotalSeconds)
}


<#
.SYNOPSIS
  Check that greedy decoding is deterministic across thread counts and batches.

.DESCRIPTION
  Same model, same prompt, temperature 0 / top_k 1: generated text must be
  identical regardless of -t or -b. Runs one llama-server per configuration
  and compares the /completion response.

  Output: results/raw/verify.json

.EXAMPLE
  .\verify_outputs.ps1
#>
param(
    [string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf',
    [int]$MaxTokens = 48,
    [string]$BuildDir = ''
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build' }
$bin = Join-Path $BuildDir 'bin\Release\llama-server.exe'
if (-not (Test-Path $bin)) { throw "llama-server.exe not found: $bin" }

$modelPath = Join-Path (Join-Path $repo '..\models') $Model
if (-not (Test-Path $modelPath)) { throw "model not found: $modelPath" }

$rawDir = Join-Path $PSScriptRoot '..\results\raw'
New-Item -ItemType Directory -Force $rawDir | Out-Null

$prompt = 'The three most important properties of a computer memory hierarchy are'
$configs = @(
    @{ name = 't1';       threads = 1;  batch = 2048; ubatch = 512 },
    @{ name = 't8';       threads = 8;  batch = 2048; ubatch = 512 },
    @{ name = 't28';      threads = 28; batch = 2048; ubatch = 512 },
    @{ name = 't8b512';   threads = 8;  batch = 512;  ubatch = 512 },
    @{ name = 't8ub256';  threads = 8;  batch = 2048; ubatch = 256 }
)

$results = @()
$baseline = $null
try {
    foreach ($cfg in $configs) {
        $port = 8191
        $log = Join-Path $env:TEMP "verify-$($cfg.name).log"
        $srv = Start-Process -FilePath $bin -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
            -ArgumentList @('-m', "`"$modelPath`"", '-c', '1024', '-t', $cfg.threads, '-b', $cfg.batch, '-ub', $cfg.ubatch,
                            '--host', '127.0.0.1', '--port', $port, '--no-warmup')

        $ok = $false
        for ($i = 0; $i -lt 120; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $h = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2 -UseBasicParsing
                if ($h.StatusCode -eq 200) { $ok = $true; break }
            } catch { }
            if ($srv.HasExited) { break }
        }
        if (-not $ok) { throw "server failed to start for $($cfg.name)" }

        $body = @{ prompt = $prompt; n_predict = $MaxTokens; temperature = 0.0; top_k = 1; stream = $false } | ConvertTo-Json
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 300
        $content = if ($resp.content) { $resp.content.Trim() } else { '' }

        if ($null -eq $baseline) { $baseline = $content }
        $results += @{
            config = $cfg.name
            chars = $content.Length
            sha256 = [System.BitConverter]::ToString(
                [System.Security.Cryptography.SHA256]::Create().ComputeHash(
                    [System.Text.Encoding]::UTF8.GetBytes($content))).Replace('-', '')
            matches_baseline = ($content -eq $baseline)
            sample = $content.Substring(0, [Math]::Min(60, $content.Length))
        }
        Write-Host ("[verify] {0,-8} chars={1,3} match={2}" -f $cfg.name, $content.Length, ($content -eq $baseline))

        Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 300
    }
} finally {
    Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}

$allMatch = ($results | Where-Object { -not $_.matches_baseline }).Count -eq 0
@{ model = $Model; prompt = $prompt; max_tokens = $MaxTokens; all_match = $allMatch; runs = $results } |
    ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 (Join-Path $rawDir 'verify.json')

if (-not $allMatch) { throw "greedy output differs across configurations" }
Write-Host '[verify] all configurations produced identical output'

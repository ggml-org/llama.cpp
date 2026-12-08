<#
.SYNOPSIS
  Start llama-server, run the concurrency benchmark, stop the server.

.EXAMPLE
  .\d5_server.ps1
#>
param(
    [string]$Model = 'Qwen3-0.6B-Q4_K_M.gguf',
    [int]$Port = 8091,
    [int]$Ctx = 2048,
    [int]$Threads = 8,
    [string]$Concurrency = '1,2,4,8',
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

$srvLog = Join-Path $env:TEMP 'd5-server.log'
$srv = Start-Process -FilePath $bin -PassThru -NoNewWindow -RedirectStandardOutput $srvLog -RedirectStandardError "$srvLog.err" `
    -ArgumentList @('-m', "`"$modelPath`"", '-c', $Ctx, '-t', $Threads, '--host', '127.0.0.1', '--port', $Port, '--no-warmup')

try {
    $ok = $false
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2 -UseBasicParsing
            if ($r.StatusCode -eq 200) { $ok = $true; break }
        } catch { }
        if ($srv.HasExited) { break }
    }
    if (-not $ok) {
        Get-Content $srvLog -Tail 20
        throw "llama-server did not become healthy"
    }

    python (Join-Path $PSScriptRoot 'server_bench.py') --port $Port --concurrency $Concurrency --out (Join-Path $rawDir 'd5-server.json')
    if ($LASTEXITCODE -ne 0) { throw "server_bench.py failed" }
} finally {
    if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue }
}

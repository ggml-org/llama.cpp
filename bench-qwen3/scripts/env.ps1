<#
.SYNOPSIS
  Record the machine/toolchain environment used for the experiments.

.DESCRIPTION
  Writes results/env-<timestamp>.json and prints a short summary.
  The file is the "environment table" source for the report.

  WMI/CIM is blocked by the sandbox on this machine, so CPU/RAM numbers
  come from a small ctypes helper instead.
#>
param([string]$OutDir = '')

$ErrorActionPreference = 'Stop'
$scriptDir = $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $scriptDir '..\results' }
New-Item -ItemType Directory -Force $OutDir | Out-Null

$ramBytes = 0
try {
    $mem = (& python (Join-Path $PSScriptRoot 'meminfo.py') 2>$null) | ConvertFrom-Json
    $ramBytes = [int64]$mem.total_bytes
} catch { }

$cpuName = (Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0' -ErrorAction SilentlyContinue).ProcessorNameString
$logical = [Environment]::ProcessorCount

$cmake = (Get-Command cmake.exe -ErrorAction SilentlyContinue)
$cmakePath = if ($cmake) { $cmake.Source } else {
    Join-Path 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin' 'cmake.exe'
}
$cmakeVer = if (Test-Path $cmakePath) { (& $cmakePath --version | Select-Object -First 1) } else { 'not found' }

$envInfo = [ordered]@{
    timestamp_utc   = (Get-Date).ToUniversalTime().ToString('o')
    cpu_name        = $cpuName
    logical_cpus    = $logical
    ram_gib         = if ($ramBytes) { [math]::Round($ramBytes / 1GB, 1) } else { $null }
    os_version      = [System.Environment]::OSVersion.VersionString
    powershell      = $PSVersionTable.PSVersion.ToString()
    python          = ((& python --version 2>&1) | Out-String).Trim()
    git             = ((& git --version 2>&1) | Out-String).Trim()
    cmake           = ($cmakeVer | Out-String).Trim()
    cmake_path      = $cmakePath
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$outFile = Join-Path $OutDir "env-$stamp.json"
$envInfo | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 $outFile
Write-Host "[env] written $outFile"
$envInfo | Format-List

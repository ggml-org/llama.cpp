<#
.SYNOPSIS
  Build llama.cpp (llama-bench / llama-cli) with MSVC + CMake on Windows.

.DESCRIPTION
  Works around two Windows/MSBuild issues seen on this machine:
    1. MSBuild file tracker (CL.exe @rsp via tracker pipes) fails under the
       restricted sandbox -> pass /p:TrackFileAccess=false.
    2. CMake's ZERO_CHECK regeneration can fail / hang -> configure with
       -DCMAKE_SUPPRESS_REGENERATION=ON.

.PARAMETER BuildDir
  Build directory (default: <repo>/build).

.PARAMETER NoNative
  Disable GGML_NATIVE (portable build, generic SIMD instead of AVX2/FMA).

.PARAMETER Clean
  Delete the build directory before configuring.

.PARAMETER Targets
  CMake targets to build (default: llama-bench, llama-cli).

.EXAMPLE
  .\build.ps1
  .\build.ps1 -NoNative -BuildDir build-generic -Targets llama-bench
#>
param(
    [string]$BuildDir = "",
    [switch]$NoNative,
    [switch]$NoOpenMP,
    [switch]$Clean,
    [ValidateSet('llama-bench', 'llama-cli', 'llama-server')]
    [string[]]$Targets = @('llama-bench', 'llama-cli')
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $BuildDir) { $BuildDir = Join-Path $repo 'build' }

function Find-VS {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe not found: $vswhere" }
    $path = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $path) { throw "No Visual Studio with C++ tools found." }
    return $path.Trim()
}

$vs = Find-VS
$cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (-not (Test-Path $cmake)) { $cmake = (Get-Command cmake.exe).Source }
$msbuild = Join-Path $vs 'MSBuild\Current\Bin\MSBuild.exe'

if ($Clean -and (Test-Path $BuildDir)) {
    Write-Host "[build] removing $BuildDir"
    Remove-Item -Recurse -Force $BuildDir
}

$native = if ($NoNative) { 'OFF' } else { 'ON' }
$openmp = if ($NoOpenMP) { 'OFF' } else { 'ON' }
Write-Host "[build] repo    = $repo"
Write-Host "[build] build   = $BuildDir"
Write-Host "[build] native  = $native"
Write-Host "[build] openmp  = $openmp"

& $cmake -S $repo -B $BuildDir -G 'Visual Studio 17 2022' -A x64 `
    -DGGML_NATIVE=$native -DGGML_OPENMP=$openmp -DLLAMA_CURL=OFF `
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF `
    -DCMAKE_SUPPRESS_REGENERATION=ON
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }

foreach ($t in $Targets) {
    Write-Host "[build] target  = $t"
    & $cmake --build $BuildDir --config Release --target $t -- `
        /p:TrackFileAccess=false /m:1 /nodeReuse:false
    if ($LASTEXITCODE -ne 0) { throw "cmake build failed for $t ($LASTEXITCODE)" }
}

$bin = Join-Path $BuildDir 'bin\Release'
foreach ($t in $Targets) {
    $exe = Join-Path $bin "$t.exe"
    if (-not (Test-Path $exe)) { throw "expected binary not found: $exe" }
    Write-Host ("[build] ok      = {0} ({1:N0} bytes)" -f $exe, (Get-Item $exe).Length)
}
Write-Host "[build] done"


<#
.SYNOPSIS
Download and install the official llama.cpp SYCL binary release package on Windows.

.DESCRIPTION
Downloads the latest (or specified) official llama.cpp Windows SYCL release archive
from GitHub Releases, extracts it locally, optionally adds it to the user PATH, and
optionally detects installed GPUs. Also supports clean removal via -Remove.

.PARAMETER Version
Release tag to install (e.g. b13801). Defaults to the latest release containing a Windows SYCL asset.

.PARAMETER InstallDir
Destination directory. Defaults to %LOCALAPPDATA%\llama.cpp-sycl.

.PARAMETER NoPath
Skip updating the current user's PATH environment variable.

.PARAMETER NoGpuDetect
Skip optional GPU detection after installation.

.PARAMETER DryRun
Resolve the release asset and display planned actions without downloading or modifying files.

.PARAMETER Remove
Uninstall llama.cpp SYCL binaries and remove the managed user PATH entry.

.EXAMPLE
.\install.ps1
Installs the latest Windows SYCL binary release to %LOCALAPPDATA%\llama.cpp-sycl.

.EXAMPLE
.\install.ps1 -Version b13801
Installs a specific release tag.

.EXAMPLE
.\install.ps1 -Remove
Uninstalls llama.cpp SYCL binaries and cleans up the user PATH.
#>
[CmdletBinding()]
param(
    [Alias("v")]
    [string]$Version = "",

    [Alias("d")]
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "llama.cpp-sycl"),

    [switch]$NoPath,
    [switch]$NoGpuDetect,
    [switch]$DryRun,
    [Alias("Uninstall")]
    [switch]$Remove,
    [Alias("h")]
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$Repo = "ggml-org/llama.cpp"

function Write-Log {
    param([string]$Message)
    Write-Host "[llama-sycl] $Message"
}

function Assert-SafeInstallDir {
    param([string]$PathToCheck)

    if ([string]::IsNullOrWhiteSpace($PathToCheck)) {
        throw "Install directory cannot be empty."
    }
    $full = [System.IO.Path]::GetFullPath($PathToCheck).TrimEnd('\')
    $root = [System.IO.Path]::GetPathRoot($full).TrimEnd('\')
    $unsafe = @(
        $root,
        $env:USERPROFILE,
        $env:LOCALAPPDATA,
        $env:SystemRoot
    ) | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\') }

    if ($unsafe -icontains $full) {
        throw "Refusing to use unsafe install directory: $PathToCheck"
    }
}

function Show-Usage {
    Get-Help $PSCommandPath -Detailed
}

if ($Help) {
    Show-Usage
    exit 0
}

function Update-UserPath {
    param(
        [string]$Entry,
        [ValidateSet("Add", "Remove")]
        [string]$Action
    )

    $normalizedTarget = $Entry.TrimEnd('\')
    $current = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @()
    if ($current) {
        $parts = $current -split ';' | Where-Object { $_ -and $_.Trim() -ne "" }
    }

    $filtered = @($parts | Where-Object { $_.TrimEnd('\') -ine $normalizedTarget })

    if ($Action -eq "Add") {
        $newParts = @($normalizedTarget) + $filtered
        $newPath = $newParts -join ';'
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        if (($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -ieq $normalizedTarget }).Count -eq 0) {
            $env:Path = "$normalizedTarget;$env:Path"
        }
        Write-Log "Added '$normalizedTarget' to User PATH."
    } else {
        if ($filtered.Count -ne $parts.Count) {
            [Environment]::SetEnvironmentVariable("Path", ($filtered -join ';'), "User")
            Write-Log "Removed '$normalizedTarget' from User PATH."
        }
    }
}

function Invoke-Uninstall {
    Assert-SafeInstallDir -PathToCheck $InstallDir
    Write-Log "Removing llama.cpp SYCL installation from $InstallDir"

    $binCandidate = Join-Path $InstallDir "bin"
    Update-UserPath -Entry $binCandidate -Action Remove
    Update-UserPath -Entry $InstallDir -Action Remove

    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
        Write-Log "Deleted $InstallDir"
    } else {
        Write-Log "Install directory not found ($InstallDir); nothing to delete."
    }

    Write-Log "Uninstall complete."
}

if ($Remove) {
    Invoke-Uninstall
    exit 0
}

function Resolve-SyclRelease {
    param([string]$RequestedVersion)

    $headers = @{
        "Accept"     = "application/vnd.github+json"
        "User-Agent" = "llama.cpp-sycl-installer"
    }
    if ($env:GITHUB_TOKEN) {
        $headers["Authorization"] = "Bearer $($env:GITHUB_TOKEN)"
    }

    if ($RequestedVersion) {
        $apiUrl = "https://api.github.com/repos/$Repo/releases/tags/$RequestedVersion"
        $resp = Invoke-RestMethod -Uri $apiUrl -Headers $headers -Method Get
        $releases = @($resp)
    } else {
        # llama.cpp publishes binary b-tags as pre-releases; query recent releases directly.
        $apiUrl = "https://api.github.com/repos/$Repo/releases?per_page=25"
        $raw = Invoke-RestMethod -Uri $apiUrl -Headers $headers -Method Get
        # Unwrap cleanly across both Windows PowerShell 5.1 and PowerShell 7+.
        $releases = @($raw | ForEach-Object { $_ })
    }

    $pattern = '^llama-.*-bin-win-sycl-x64\.zip$'
    foreach ($rel in $releases) {
        if ($rel.draft) { continue }
        foreach ($asset in @($rel.assets)) {
            if ($asset.name -match $pattern -and $asset.browser_download_url) {
                return [PSCustomObject]@{
                    Tag         = $rel.tag_name
                    AssetName   = $asset.name
                    DownloadUrl = $asset.browser_download_url
                }
            }
        }
    }

    $verLabel = if ($RequestedVersion) { $RequestedVersion } else { "latest" }
    throw "No Windows SYCL release package found (Version='$verLabel')."
}

function Invoke-GpuDetection {
    param([string]$BinDir)

    Write-Log "Detecting Intel/SYCL GPUs..."
    $lsDev = Join-Path $BinDir "llama-ls-sycl-device.exe"
    if (Test-Path $lsDev) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $lsOut = & $lsDev 2>$null
            if ($LASTEXITCODE -eq 0 -and $lsOut) {
                $lsOut | Write-Host
                return
            }
        } catch {
            # Fall back to CIM device listing if Intel GPU driver/Level Zero runtime is unavailable.
        } finally {
            $ErrorActionPreference = $prevEap
        }
        Write-Log "llama-ls-sycl-device.exe could not list SYCL devices; falling back to Windows GPU detection."
    }

    try {
        $gpus = Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop |
            Select-Object Name, DriverVersion
        if ($gpus) {
            $gpus | Format-Table -AutoSize | Out-String | Write-Host
        } else {
            Write-Log "No video controllers reported."
        }
    } catch {
        Write-Log "Skipping GPU detection ($($_.Exception.Message))."
    }
}

Assert-SafeInstallDir -PathToCheck $InstallDir
$resolved = Resolve-SyclRelease -RequestedVersion $Version
Write-Log "Resolved release : $($resolved.Tag)"
Write-Log "Package          : $($resolved.AssetName)"
Write-Log "Download URL     : $($resolved.DownloadUrl)"
Write-Log "Install dir      : $InstallDir"

if ($DryRun) {
    Write-Log "Dry run complete (no files modified)."
    exit 0
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("llama-sycl-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

try {
    $archivePath = Join-Path $tempRoot $resolved.AssetName
    $extractDir  = Join-Path $tempRoot "extracted"
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null

    Write-Log "Downloading $($resolved.AssetName)..."
    $curlExe = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curlExe) {
        & $curlExe.Source -fL --retry 3 --retry-delay 2 $resolved.DownloadUrl -o $archivePath
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed to download $($resolved.DownloadUrl) (exit code $LASTEXITCODE)"
        }
    } else {
        $prevProgress = $ProgressPreference
        $ProgressPreference = "SilentlyContinue"
        try {
            Invoke-WebRequest -Uri $resolved.DownloadUrl -OutFile $archivePath -UseBasicParsing
        } finally {
            $ProgressPreference = $prevProgress
        }
    }

    Write-Log "Extracting archive..."
    Expand-Archive -Path $archivePath -DestinationPath $extractDir -Force

    # Flatten single top-level directory if present in archive
    $topItems = @(Get-ChildItem -Path $extractDir)
    $srcRoot = $extractDir
    if ($topItems.Count -eq 1 -and $topItems[0].PSIsContainer) {
        $srcRoot = $topItems[0].FullName
    }

    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    Copy-Item -Path (Join-Path $srcRoot "*") -Destination $InstallDir -Recurse -Force

    Set-Content -Path (Join-Path $InstallDir ".version") -Value $resolved.Tag -Encoding UTF8
    Set-Content -Path (Join-Path $InstallDir ".asset") -Value $resolved.AssetName -Encoding UTF8

    $binDir = $InstallDir
    if (Test-Path (Join-Path $InstallDir "bin")) {
        $binDir = Join-Path $InstallDir "bin"
    }

    if (-not $NoPath) {
        Update-UserPath -Entry $binDir -Action Add
    }

    if (-not $NoGpuDetect) {
        Invoke-GpuDetection -BinDir $binDir
    }

    Write-Host ""
    Write-Log "Installation complete ($($resolved.Tag))!"
    Write-Host "  Installed to : $InstallDir"
    Write-Host "  Binaries     : $binDir"
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  1. Open a new terminal so the updated PATH takes effect."
    Write-Host "  2. Download a GGUF model and launch llama.cpp manually, for example:"
    Write-Host '       llama-cli.exe -m C:\path\to\model.gguf -ngl 99 -p "Hello"'
    Write-Host '       llama-server.exe -m C:\path\to\model.gguf -ngl 99 --port 8080'
    Write-Host ""
    Write-Host "To uninstall later:"
    Write-Host "  .\install.ps1 -Remove -InstallDir `"$InstallDir`""
} finally {
    if (Test-Path $tempRoot) {
        Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

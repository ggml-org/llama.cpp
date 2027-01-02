<#
.SYNOPSIS
Download and install the official llama.cpp SYCL binary release package on Windows.

.DESCRIPTION
Downloads the latest (or specified) official llama.cpp Windows SYCL release archive
directly from https://github.com (without api.github.com calls so shared proxies do
not hit unauthenticated API rate limits), extracts it locally, optionally updates
User PATH, and detects GPUs via `llama cli --list-devices`.

Two installation modes are supported:
- Default (`%LOCALAPPDATA%\Microsoft\WindowsApps`): installs SYCL binaries into the
  Microsoft Store llama.cpp target folder so SYCL replaces `llama.exe` and can be
  started from the llama.cpp toolbar. Tracks installed files in a manifest so
  `-Remove` only deletes SYCL-installed files and never touches other WindowsApps
  entries.
- Standalone (`-Standalone` or custom `-InstallDir`): installs into a dedicated
  directory (`%LOCALAPPDATA%\llama.cpp-sycl` by default) for manual startup.

.PARAMETER Version
Release tag to install (e.g. b13801). Defaults to the latest release containing a Windows SYCL asset.

.PARAMETER InstallDir
Destination directory. Defaults to `%LOCALAPPDATA%\Microsoft\WindowsApps` (or
`%LOCALAPPDATA%\llama.cpp-sycl` when `-Standalone` is passed).

.PARAMETER Standalone
Install into a dedicated `%LOCALAPPDATA%\llama.cpp-sycl` directory instead of
`%LOCALAPPDATA%\Microsoft\WindowsApps`.

.PARAMETER NoPath
Skip updating the current user's PATH environment variable.

.PARAMETER NoGpuDetect
Skip optional GPU detection after installation.

.PARAMETER DryRun
Resolve the release asset and display planned actions without downloading or modifying files.

.PARAMETER Remove
Uninstall llama.cpp SYCL binaries cleanly (manifest-scoped for shared folders like
WindowsApps, or full directory removal for standalone installs).

.EXAMPLE
.\install.ps1
Installs the latest Windows SYCL binary release into %LOCALAPPDATA%\Microsoft\WindowsApps.

.EXAMPLE
.\install.ps1 -Standalone
Installs the latest Windows SYCL binary release into %LOCALAPPDATA%\llama.cpp-sycl.

.EXAMPLE
.\install.ps1 -Version b13801
Installs a specific release tag.

.EXAMPLE
.\install.ps1 -Remove
Uninstalls llama.cpp SYCL binaries installed by this script.
#>
[CmdletBinding()]
param(
    [Alias("v")]
    [string]$Version = "",

    [Alias("d")]
    [string]$InstallDir = "",

    [switch]$Standalone,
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
$WindowsAppsDir = Join-Path $env:LOCALAPPDATA "Microsoft\WindowsApps"
$StandaloneDir  = Join-Path $env:LOCALAPPDATA "llama.cpp-sycl"
$StateDir       = Join-Path $env:LOCALAPPDATA "llama.cpp-sycl-state"

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = if ($Standalone) { $StandaloneDir } else { $WindowsAppsDir }
}

function Write-Log {
    param([string]$Message)
    Write-Host "[llama-sycl] $Message"
}

function Get-NormalizedPath {
    param([string]$PathValue)
    return [System.IO.Path]::GetFullPath($PathValue).TrimEnd('\')
}

function Test-IsSharedInstallDir {
    param([string]$PathToCheck)
    $full = Get-NormalizedPath $PathToCheck
    $winApps = Get-NormalizedPath $WindowsAppsDir
    return ($full -ieq $winApps)
}

function Assert-SafeInstallDir {
    param([string]$PathToCheck)

    if ([string]::IsNullOrWhiteSpace($PathToCheck)) {
        throw "Install directory cannot be empty."
    }
    $full = Get-NormalizedPath $PathToCheck
    $root = [System.IO.Path]::GetPathRoot($full).TrimEnd('\')
    $unsafe = @(
        $root,
        $env:USERPROFILE,
        $env:LOCALAPPDATA,
        $env:SystemRoot
    ) | Where-Object { $_ } | ForEach-Object { Get-NormalizedPath $_ }

    if ($unsafe -icontains $full) {
        throw "Refusing to use unsafe install directory: $PathToCheck"
    }
}

function Get-ManifestPath {
    param([string]$TargetDir)
    if (Test-IsSharedInstallDir $TargetDir) {
        return Join-Path $StateDir "windowsapps-manifest.txt"
    }
    return Join-Path $TargetDir ".llama-sycl-manifest.txt"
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

    if (Test-IsSharedInstallDir $InstallDir) {
        $manifest = Get-ManifestPath -TargetDir $InstallDir
        if (Test-Path $manifest) {
            $removed = 0
            Get-Content -Path $manifest | Where-Object { $_ -and $_.Trim() -ne "" } | ForEach-Object {
                $itemPath = Join-Path $InstallDir $_
                if (Test-Path $itemPath) {
                    Remove-Item -Path $itemPath -Force -ErrorAction SilentlyContinue
                    $removed++
                }
            }
            Remove-Item -Path $manifest -Force -ErrorAction SilentlyContinue
            Write-Log "Removed $removed SYCL file(s) from $InstallDir (left unrelated WindowsApps entries intact)."
        } else {
            Write-Log "No SYCL manifest found for $InstallDir; nothing deleted to keep WindowsApps safe."
        }
        Write-Log "Uninstall complete."
        return
    }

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

function Get-WebContent {
    param([string]$Uri)
    $headers = @{ "User-Agent" = "llama.cpp-sycl-installer" }
    $resp = Invoke-WebRequest -Uri $Uri -Headers $headers -UseBasicParsing
    return $resp.Content
}

function Find-SyclAssetInTag {
    param([string]$Tag)

    $assetsUrl = "https://github.com/$Repo/releases/expanded_assets/$Tag"
    try {
        $html = Get-WebContent -Uri $assetsUrl
    } catch {
        return $null
    }

    $pattern = "/$([regex]::Escape($Repo))/releases/download/[^`"<> ]+/llama-[^`"<> ]*-bin-win-sycl-x64\.zip"
    $m = [regex]::Match($html, $pattern)
    if ($m.Success) {
        $relPath = $m.Value
        return [PSCustomObject]@{
            Tag         = $Tag
            AssetName   = [System.IO.Path]::GetFileName($relPath)
            DownloadUrl = "https://github.com$relPath"
        }
    }
    return $null
}

function Resolve-SyclRelease {
    param([string]$RequestedVersion)

    if ($RequestedVersion) {
        $found = Find-SyclAssetInTag -Tag $RequestedVersion
        if ($found) { return $found }
        throw "No Windows SYCL release package found for tag '$RequestedVersion' on https://github.com/$Repo/releases."
    }

    # Query github.com directly so shared proxies do not hit api.github.com rate limits.
    $releasesUrl = "https://github.com/$Repo/releases"
    $html = Get-WebContent -Uri $releasesUrl
    $tagPattern = "/$([regex]::Escape($Repo))/releases/tag/([A-Za-z0-9._-]+)"
    $seen = New-Object 'System.Collections.Generic.HashSet[string]'
    $tags = @()
    foreach ($m in [regex]::Matches($html, $tagPattern)) {
        $t = $m.Groups[1].Value
        if ($seen.Add($t)) {
            $tags += $t
        }
    }

    $checked = 0
    foreach ($tag in $tags) {
        $found = Find-SyclAssetInTag -Tag $tag
        if ($found) { return $found }
        $checked++
        if ($checked -ge 15) { break }
    }

    throw "No Windows SYCL release package found in recent releases on https://github.com/$Repo/releases."
}

function Invoke-GpuDetection {
    param([string]$BinDir)

    Write-Log "Detecting Intel/SYCL GPUs..."
    $llamaExe = Join-Path $BinDir "llama.exe"
    $llamaCliExe = Join-Path $BinDir "llama-cli.exe"
    $cmdExe = $null
    $cmdArgs = @()

    if (Test-Path $llamaExe) {
        $cmdExe = $llamaExe
        $cmdArgs = @("cli", "--list-devices")
    } elseif (Test-Path $llamaCliExe) {
        $cmdExe = $llamaCliExe
        $cmdArgs = @("--list-devices")
    }

    if ($cmdExe) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $lsOut = & $cmdExe @cmdArgs 2>$null
            if ($LASTEXITCODE -eq 0 -and $lsOut) {
                $lsOut | Write-Host
                return
            }
        } catch {
            # Fall back to CIM device listing if Intel GPU driver/Level Zero runtime is unavailable.
        } finally {
            $ErrorActionPreference = $prevEap
        }
        Write-Log "$([System.IO.Path]::GetFileName($cmdExe)) $($cmdArgs -join ' ') could not list SYCL devices; falling back to Windows GPU detection."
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
$isSharedDir = Test-IsSharedInstallDir $InstallDir
$resolved = Resolve-SyclRelease -RequestedVersion $Version
$modeLabel = if ($isSharedDir) { "WindowsApps (overlay / MS Store compatible)" } else { "Standalone" }

Write-Log "Mode             : $modeLabel"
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

    # For WindowsApps overlay installs, also flatten a nested bin\ subfolder so llama.exe lands directly in WindowsApps.
    if ($isSharedDir -and (Test-Path (Join-Path $srcRoot "bin"))) {
        $srcRoot = Join-Path $srcRoot "bin"
    }

    if (-not $isSharedDir -and (Test-Path $InstallDir)) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

    $installedRelFiles = @()
    $srcRootFull = Get-NormalizedPath $srcRoot
    Get-ChildItem -Path $srcRoot -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($srcRootFull.Length).TrimStart('\')
        $dest = Join-Path $InstallDir $rel
        $destParent = Split-Path -Path $dest -Parent
        if (-not (Test-Path $destParent)) {
            New-Item -ItemType Directory -Path $destParent -Force | Out-Null
        }
        Copy-Item -Path $_.FullName -Destination $dest -Force
        $installedRelFiles += $rel
    }

    $manifestPath = Get-ManifestPath -TargetDir $InstallDir
    $manifestParent = Split-Path -Path $manifestPath -Parent
    if (-not (Test-Path $manifestParent)) {
        New-Item -ItemType Directory -Path $manifestParent -Force | Out-Null
    }
    Set-Content -Path $manifestPath -Value $installedRelFiles -Encoding UTF8

    if (-not $isSharedDir) {
        Set-Content -Path (Join-Path $InstallDir ".version") -Value $resolved.Tag -Encoding UTF8
        Set-Content -Path (Join-Path $InstallDir ".asset") -Value $resolved.AssetName -Encoding UTF8
    } else {
        Set-Content -Path (Join-Path $StateDir "windowsapps-version.txt") -Value "$($resolved.Tag)`t$($resolved.AssetName)" -Encoding UTF8
    }

    $binDir = $InstallDir
    if (-not $isSharedDir -and (Test-Path (Join-Path $InstallDir "bin"))) {
        $binDir = Join-Path $InstallDir "bin"
    }

    if (-not $NoPath -and -not $isSharedDir) {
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
    if ($isSharedDir) {
        Write-Host "  1. If you installed the llama.cpp app from Microsoft Store, launch it from the llama.cpp toolbar to use SYCL."
        Write-Host "  2. Or run directly from any terminal:"
    } else {
        Write-Host "  1. Open a new terminal so the updated PATH takes effect."
        Write-Host "  2. List devices or run a GGUF model, for example:"
    }
    Write-Host '       llama cli --list-devices'
    Write-Host '       llama cli -m C:\path\to\model.gguf -ngl 99 -p "Hello"'
    Write-Host '       llama server -m C:\path\to\model.gguf -ngl 99 --port 8080'
    Write-Host ""
    Write-Host "To uninstall later:"
    if ($isSharedDir) {
        Write-Host "  .\install.ps1 -Remove"
    } else {
        Write-Host "  .\install.ps1 -Remove -InstallDir `"$InstallDir`""
    }
} finally {
    if (Test-Path $tempRoot) {
        Remove-Item -Path $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

<#
.SYNOPSIS
    Build and install Vii Assistant on Windows, and install the `vii-run-dev` command.

.DESCRIPTION
    1. Installs a `vii-run-dev.cmd` shim into `%USERPROFILE%\.local\bin` and adds that
       folder to your Windows User PATH so `vii-run-dev` works from PowerShell, CMD,
       or Win+R (launching directly from live WSL source in ~1s without rebuilding).
    2. Unless `-DevOnly` is passed, runs `scripts/build_windows.ps1` (with `-Fast` by
       default), stops any running Vii Assistant instances, runs the generated Inno Setup
       installer silently, and launches the installed `vii-assistant.exe`.

.PARAMETER DevOnly
    Skip PyInstaller and Inno Setup: only sync the lightweight dev venv and install
    the `vii-run-dev.cmd` command on Windows PATH.

.PARAMETER Release
    Use full LZMA2 release compression instead of fast zip/1 compression.

.PARAMETER SkipWebBuild
    Skip `npm run build:vii` and reuse existing `assistant/web/_web_app_dist`.

.PARAMETER DesktopIcon
    Create a Desktop shortcut during silent install.

.PARAMETER Autostart
    Enable start-on-Windows-login during silent install.

.PARAMETER Interactive
    Show the Inno Setup wizard UI instead of installing silently.

.PARAMETER NoLaunch
    Do not launch `vii-assistant.exe` after installing.
#>
[CmdletBinding()]
param(
    [string]$BuildRoot = (Join-Path $env:LOCALAPPDATA "vii-assistant-build"),
    [string]$DevRoot = (Join-Path $env:LOCALAPPDATA "vii-assistant-dev"),
    [switch]$DevOnly,
    [switch]$Patch,
    [switch]$Direct,
    [switch]$SkipDeps,
    [switch]$NoClean,
    [switch]$Release,
    [switch]$SkipWebBuild,
    [switch]$DesktopIcon,
    [switch]$Autostart,
    [switch]$Interactive,
    [switch]$NoLaunch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$SivkitDir = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot "..\sivkit\python"))
$DevScript = Join-Path $PSScriptRoot "dev_windows.ps1"
$BuildScript = Join-Path $PSScriptRoot "build_windows.ps1"
$PyprojectPath = Join-Path $RepoRoot "pyproject.toml"

function Get-ViiBundleFingerprint {
    param([string]$RepoPath, [string]$SivkitPath)
    $fpParts = @()
    foreach ($fpFile in @(
        (Join-Path $RepoPath "pyproject.toml"),
        (Join-Path $SivkitPath "pyproject.toml"),
        (Join-Path $RepoPath "deploy\vii-assistant.spec"),
        (Join-Path $RepoPath "deploy\pyinstaller_entry.py")
    )) {
        if (Test-Path $fpFile) {
            $fpContent = Get-Content -Path $fpFile -Raw
            if ($fpFile.EndsWith("pyproject.toml")) {
                $fpContent = [regex]::Replace($fpContent, '(?m)^\s*version\s*=.*$', '')
            }
            $fpParts += "$(Split-Path -Leaf $fpFile):$fpContent"
        }
    }
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    try {
        $fpBytes = [System.Text.Encoding]::UTF8.GetBytes(($fpParts -join "`n---`n"))
        return ([System.BitConverter]::ToString($sha256.ComputeHash($fpBytes)) -replace '-', '').ToLowerInvariant()
    } finally {
        $sha256.Dispose()
    }
}

function Read-GitHead {
    param([string]$RepoPath)
    $gitDir = Join-Path $RepoPath ".git"
    if (Test-Path $gitDir -PathType Leaf) {
        $line = (Get-Content -Path $gitDir -Raw).Trim()
        if ($line -match '^gitdir:\s*(.+)$') {
            $gitDir = $Matches[1].Trim()
            if (-not [System.IO.Path]::IsPathRooted($gitDir)) {
                $gitDir = [System.IO.Path]::GetFullPath((Join-Path $RepoPath $gitDir))
            }
        }
    }
    $headFile = Join-Path $gitDir "HEAD"
    if (-not (Test-Path $headFile)) {
        return @{ Commit = ""; Branch = "" }
    }
    $head = (Get-Content -Path $headFile -Raw).Trim()
    if ($head -match '^ref:\s*(.+)$') {
        $ref = $Matches[1].Trim()
        $branch = if ($ref.StartsWith("refs/heads/")) { $ref.Substring(11) } else { $ref }
        $refPath = Join-Path $gitDir ($ref -replace '/', '\')
        $commit = ""
        if (Test-Path $refPath) {
            $commit = (Get-Content -Path $refPath -Raw).Trim()
        } else {
            $packedRefs = Join-Path $gitDir "packed-refs"
            if (Test-Path $packedRefs) {
                foreach ($row in Get-Content -Path $packedRefs) {
                    if ($row -match "^([0-9a-fA-F]{40})\s+$([regex]::Escape($ref))$") {
                        $commit = $Matches[1]
                        break
                    }
                }
            }
        }
        return @{ Commit = $commit; Branch = $branch }
    }
    return @{ Commit = $head; Branch = "" }
}

function Stop-RunningVii {
    Get-Process -Name "vii-assistant" -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host "==> Stopping vii-assistant.exe (PID $($_.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and ($_.CommandLine -match 'assistant\.(main|inference\.server)')
    } | ForEach-Object {
        Write-Host "==> Stopping dev assistant process (PID $($_.ProcessId))..." -ForegroundColor Yellow
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 400
}

function Invoke-RobocopyMirror {
    param([string]$Source, [string]$Destination, [string[]]$ExtraArgs = @())
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    $rcArgs = @($Source, $Destination, "/MIR", "/MT:8", "/R:3", "/W:1", "/NFL", "/NDL", "/NJH", "/NJS", "/NP") + $ExtraArgs
    & robocopy @rcArgs | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy ($Source -> $Destination) failed with exit code $LASTEXITCODE"
    }
    $global:LASTEXITCODE = 0
}

# 1. Install `vii-run-dev.cmd` into %USERPROFILE%\.local\bin and ensure it's on User PATH
$BinDir = Join-Path $env:USERPROFILE ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$ShimPath = Join-Path $BinDir "vii-run-dev.cmd"
$ShimContent = @"
@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$DevScript" -KillExisting %*
exit /b %ERRORLEVEL%
"@
Set-Content -Path $ShimPath -Value $ShimContent -Encoding Ascii
Write-Host "==> Installed Windows command: $ShimPath" -ForegroundColor Green

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$pathEntries = @()
if ($userPath) {
    $pathEntries = $userPath -split ";" | Where-Object { $_.Trim() -ne "" }
}
$hasBinDir = $false
foreach ($entry in $pathEntries) {
    if ($entry.TrimEnd("\") -ieq $BinDir.TrimEnd("\")) {
        $hasBinDir = $true
        break
    }
}
if (-not $hasBinDir) {
    $newUserPath = (@($pathEntries) + $BinDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    if (-not (($env:Path -split ";") -contains $BinDir)) {
        $env:Path = "$BinDir;$env:Path"
    }
    Write-Host "==> Added $BinDir to Windows User PATH (open a new shell if needed)." -ForegroundColor Cyan
}

if ($DevOnly) {
    Write-Host "==> Syncing lightweight Windows dev venv..." -ForegroundColor Cyan
    & $DevScript -DevRoot $DevRoot -SyncOnly
    if ($LASTEXITCODE -ne 0) { throw "dev_windows.ps1 -SyncOnly failed (exit $LASTEXITCODE)" }
    Write-Host "==> Ready. Run 'vii-run-dev' (or 'vii-run-dev -Background') to start instantly from live source." -ForegroundColor Green
    exit 0
}

# Read version
$AppVersion = "0.1.0"
if (Test-Path $PyprojectPath) {
    $match = Select-String -Path $PyprojectPath -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1
    if ($match) {
        $AppVersion = $match.Matches[0].Groups[1].Value
    }
}

$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\Vii Assistant"
$InstalledExe = Join-Path $InstallDir "vii-assistant.exe"

# Fast in-place patch mode: sync unpacked first-party source trees (`assistant/`, `agents/`,
# `sivkit/`) + `_build_info.json` straight into the installed `_internal/` folder (~3-5s).
# Automatically falls back to `-Direct` PyInstaller rebuild if not yet patchable or deps changed.
if ($Patch) {
    $patchMarkerPath = Join-Path $InstallDir "_internal\.patchable.json"
    $currentFingerprint = Get-ViiBundleFingerprint -RepoPath $RepoRoot -SivkitPath $SivkitDir
    $canPatch = $false
    $markerExists = Test-Path $patchMarkerPath
    if ((Test-Path $InstalledExe) -and $markerExists) {
        try {
            $marker = Get-Content -Path $patchMarkerPath -Raw | ConvertFrom-Json
            if ($marker.schema -eq 1 -and $marker.fingerprint -eq $currentFingerprint) {
                $canPatch = $true
            }
        } catch {
            $canPatch = $false
        }
    }

    if ($canPatch) {
        Write-Host "==> Fast-patching installed Vii Assistant v$AppVersion in $InstallDir..." -ForegroundColor Cyan
        Stop-RunningVii

        $internalDir = Join-Path $InstallDir "_internal"
        Invoke-RobocopyMirror -Source (Join-Path $RepoRoot "assistant") -Destination (Join-Path $internalDir "assistant") -ExtraArgs @("/XD", "__pycache__", "/XF", "*.pyc", "*.pyo", "_build_info.json")
        if (Test-Path (Join-Path $RepoRoot "agents")) {
            Invoke-RobocopyMirror -Source (Join-Path $RepoRoot "agents") -Destination (Join-Path $internalDir "agents") -ExtraArgs @("/XD", "__pycache__", "/XF", "*.pyc", "*.pyo")
        }
        if (Test-Path (Join-Path $SivkitDir "sivkit")) {
            Invoke-RobocopyMirror -Source (Join-Path $SivkitDir "sivkit") -Destination (Join-Path $internalDir "sivkit") -ExtraArgs @("/XD", "__pycache__", "/XF", "*.pyc", "*.pyo")
        }

        $gitInfo = Read-GitHead -RepoPath $RepoRoot
        $commit = $gitInfo.Commit
        $shortCommit = if ($commit.Length -ge 7) { $commit.Substring(0, 7) } else { $commit }
        $updateUrl = if ($env:VII_UPDATE_URL) { $env:VII_UPDATE_URL } else { "http://127.0.0.1:4199/updates/vii-assistant/latest.json" }
        $buildInfoObj = [ordered]@{
            schema_version = 1
            version        = $AppVersion
            commit         = $commit
            short_commit   = $shortCommit
            branch         = $gitInfo.Branch
            built_at       = [DateTime]::UtcNow.ToString("o")
            update_url     = $updateUrl
        }
        $buildInfoPath = Join-Path $internalDir "assistant\_build_info.json"
        $buildInfoJson = ($buildInfoObj | ConvertTo-Json -Depth 4) + "`n"
        [System.IO.File]::WriteAllText($buildInfoPath, $buildInfoJson, [System.Text.UTF8Encoding]::new($false))
        Write-Host "==> Patched Vii Assistant v$AppVersion ($shortCommit on $($gitInfo.Branch)) in $InstallDir" -ForegroundColor Green

        if (-not $NoLaunch -and (Test-Path $InstalledExe)) {
            Write-Host "==> Launching Vii Assistant..." -ForegroundColor Green
            Start-Process -FilePath $InstalledExe
        }
        exit 0
    } else {
        if (-not (Test-Path $InstalledExe)) {
            Write-Host "==> Installed Vii Assistant not found; running one-time -Direct PyInstaller build..." -ForegroundColor Yellow
        } elseif (-not $markerExists) {
            Write-Host "==> Installed Vii Assistant is not yet patchable; running one-time -Direct PyInstaller build..." -ForegroundColor Yellow
        } else {
            Write-Host "==> Dependencies or PyInstaller spec changed; running -Direct PyInstaller rebuild..." -ForegroundColor Yellow
            $SkipDeps = $false
        }
        $Direct = $true
    }
}

# 2. Build app bundle (+ optional Inno Setup installer)
$buildParams = @{
    BuildRoot = $BuildRoot
}
if (-not $Release) {
    $buildParams["Fast"] = $true
}
if ($SkipWebBuild) {
    $buildParams["SkipWebBuild"] = $true
}
if ($Direct) {
    $buildParams["SkipInstaller"] = $true
}
if ($SkipDeps) {
    $buildParams["SkipDeps"] = $true
}
if ($NoClean) {
    $buildParams["NoClean"] = $true
}

& $BuildScript @buildParams
if ($LASTEXITCODE -ne 0) { throw "build_windows.ps1 failed (exit $LASTEXITCODE)" }

# 3. Stop any running Vii Assistant (frozen or dev) so upgrade replaces binaries cleanly
Stop-RunningVii

if ($Direct) {
    $AppDistDir = Join-Path $BuildRoot "dist\vii-assistant"
    if (-not (Test-Path (Join-Path $AppDistDir "vii-assistant.exe"))) {
        throw "Built app bundle not found at $AppDistDir"
    }
    Write-Host "==> Syncing bundle directly to $InstallDir (skipping Inno Setup)..." -ForegroundColor Cyan
    Invoke-RobocopyMirror -Source $AppDistDir -Destination $InstallDir
    Write-Host "==> Synced Vii Assistant v$AppVersion to $InstalledExe" -ForegroundColor Green
} else {
    $SetupExe = Join-Path $BuildRoot "installer\vii-assistant-setup-$AppVersion.exe"
    if (-not (Test-Path $SetupExe)) {
        throw "Installer not found at $SetupExe (is Inno Setup 6 installed? Run: winget install JRSoftware.InnoSetup)"
    }

    # 4. Run installer
    $installerArgs = @()
    if (-not $Interactive) {
        $installerArgs += @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CLOSEAPPLICATIONS")
        $tasks = @()
        if ($DesktopIcon) { $tasks += "desktopicon" }
        if ($Autostart) { $tasks += "autostart" }
        if ($tasks.Count -gt 0) {
            $installerArgs += ("/MERGETASKS=" + ($tasks -join ","))
        }
    }

    Write-Host "==> Running installer: $SetupExe $($installerArgs -join ' ')" -ForegroundColor Cyan
    $proc = Start-Process -FilePath $SetupExe -ArgumentList $installerArgs -Wait -PassThru
    if ($proc.ExitCode -ne 0) {
        throw "Installer exited with code $($proc.ExitCode)"
    }
    Write-Host "==> Installed Vii Assistant v$AppVersion to $InstalledExe" -ForegroundColor Green
}

if (-not $NoLaunch -and (Test-Path $InstalledExe)) {
    Write-Host "==> Launching Vii Assistant..." -ForegroundColor Green
    Start-Process -FilePath $InstalledExe
}

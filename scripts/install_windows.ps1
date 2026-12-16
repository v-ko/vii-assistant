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
$DevScript = Join-Path $PSScriptRoot "dev_windows.ps1"
$BuildScript = Join-Path $PSScriptRoot "build_windows.ps1"
$PyprojectPath = Join-Path $RepoRoot "pyproject.toml"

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

# 2. Build app bundle + Inno Setup installer
$buildParams = @{
    BuildRoot = $BuildRoot
}
if (-not $Release) {
    $buildParams["Fast"] = $true
}
if ($SkipWebBuild) {
    $buildParams["SkipWebBuild"] = $true
}

& $BuildScript @buildParams
if ($LASTEXITCODE -ne 0) { throw "build_windows.ps1 failed (exit $LASTEXITCODE)" }

# Read version to locate generated installer
$AppVersion = "0.1.0"
if (Test-Path $PyprojectPath) {
    $match = Select-String -Path $PyprojectPath -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1
    if ($match) {
        $AppVersion = $match.Matches[0].Groups[1].Value
    }
}
$SetupExe = Join-Path $BuildRoot "installer\vii-assistant-setup-$AppVersion.exe"
if (-not (Test-Path $SetupExe)) {
    throw "Installer not found at $SetupExe (is Inno Setup 6 installed? Run: winget install JRSoftware.InnoSetup)"
}

# 3. Stop any running Vii Assistant (frozen or dev) so installer upgrades cleanly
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
Start-Sleep -Milliseconds 300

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

$InstalledExe = Join-Path $env:LOCALAPPDATA "Programs\Vii Assistant\vii-assistant.exe"
Write-Host "==> Installed Vii Assistant v$AppVersion to $InstalledExe" -ForegroundColor Green

if (-not $NoLaunch -and (Test-Path $InstalledExe)) {
    Write-Host "==> Launching Vii Assistant..." -ForegroundColor Green
    Start-Process -FilePath $InstalledExe
}

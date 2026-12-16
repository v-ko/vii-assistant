<#
.SYNOPSIS
    Run or debug Vii Assistant on Windows directly from live WSL source (no PyInstaller).

.DESCRIPTION
    Creates a lightweight Python 3.13 venv on fast local NTFS (`%LOCALAPPDATA%\vii-assistant-dev\venv`)
    containing only third-party runtime dependencies + debugpy, then launches Windows `python.exe`
    with `PYTHONPATH` pointing straight to the live `vii-assistant` and `sivkit/python` trees.

    Safe to invoke directly from a WSL UNC path or via WSL interop (`powershell.exe`).

.PARAMETER DevRoot
    Local Windows directory for the dev venv. Defaults to "$env:LOCALAPPDATA\vii-assistant-dev".

.PARAMETER DebugPy
    Connect to a listening debugpy adapter (e.g. VS Code Remote-WSL `listen` on port 5678).

.PARAMETER DebugPort
    TCP port for `debugpy --connect 127.0.0.1:<port>`. Defaults to 5678.

.PARAMETER DelayMs
    Optional delay in milliseconds before launching Python (useful with VS Code preLaunchTask
    so the debugpy listener opens before `--connect` dials in).

.PARAMETER KillExisting
    Stop any running `vii-assistant` instance (frozen or dev) before launching.

.PARAMETER ReinstallDeps
    Force reinstalling third-party runtime dependencies + debugpy into the dev venv.

.PARAMETER SyncOnly
    Create/sync the dev venv and exit without launching the app.

.PARAMETER Background
    Launch detached (using pythonw.exe when available) and return immediately.

.PARAMETER IsolatedConfig
    Use a temporary VII_CONFIG_DIR so the user's real config.json is not modified.

.PARAMETER NoDebug
    Launch without passing --debug to assistant.main.

.PARAMETER ExtraArgs
    Additional CLI arguments passed to `assistant.main` (e.g. `--command toggle_recording`).
#>
[CmdletBinding()]
param(
    [string]$DevRoot = (Join-Path $env:LOCALAPPDATA "vii-assistant-dev"),
    [switch]$DebugPy,
    [int]$DebugPort = 5678,
    [int]$DelayMs = 0,
    [switch]$KillExisting,
    [switch]$ReinstallDeps,
    [switch]$SyncOnly,
    [switch]$Background,
    [switch]$IsolatedConfig,
    [switch]$NoDebug,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$SivkitDir = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot "..\sivkit\python"))
$VenvDir = Join-Path $DevRoot "venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$DepsStamp = Join-Path $DevRoot "deps.stamp"

New-Item -ItemType Directory -Force -Path $DevRoot | Out-Null

# 1. Ensure Python 3.13 dev venv exists on local NTFS
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not (Test-Path $VenvPython)) {
    Write-Host "==> Creating Windows Python 3.13 dev venv at $VenvDir..." -ForegroundColor Cyan
    if ($uv) {
        & uv venv $VenvDir --python 3.13
    } else {
        & py -3.13 -m venv $VenvDir
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python 3.13 dev venv" }
    $ReinstallDeps = $true
}

# 2. Install only third-party runtime deps + debugpy (keep vii-assistant & sivkit live via PYTHONPATH)
$ViiPyproject = Join-Path $RepoRoot "pyproject.toml"
$SivkitPyproject = Join-Path $SivkitDir "pyproject.toml"
$stampContent = @(
    (Get-Item $ViiPyproject).LastWriteTimeUtc.Ticks
    if (Test-Path $SivkitPyproject) { (Get-Item $SivkitPyproject).LastWriteTimeUtc.Ticks } else { 0 }
) -join ":"

if ($ReinstallDeps -or -not (Test-Path $DepsStamp) -or ((Get-Content $DepsStamp -Raw).Trim() -ne $stampContent)) {
    Write-Host "==> Syncing third-party runtime deps + debugpy into dev venv..." -ForegroundColor Cyan
    $depExtract = @'
import pathlib, re, sys, tomllib

deps = []
for p in sys.argv[1:]:
    path = pathlib.Path(p)
    if not path.is_file():
        continue
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for req in data.get("project", {}).get("dependencies", []):
        name = re.split(r"[<>=!~;\[\s]", req.strip(), maxsplit=1)[0].lower()
        if name in ("sivkit", "vii-assistant"):
            continue
        deps.append(req)
    for req in data.get("project", {}).get("optional-dependencies", {}).get("inference-local", []):
        deps.append(req)
deps.append("debugpy")
print("\n".join(dict.fromkeys(deps)))
'@
    $depList = ($depExtract | & $VenvPython - $ViiPyproject $SivkitPyproject) -split "`r?`n" | Where-Object { $_.Trim() }
    if ($LASTEXITCODE -ne 0 -or -not $depList) { throw "Failed to parse dependencies from pyproject.toml" }

    if ($uv) {
        & uv pip install --python $VenvPython @depList
    } else {
        & $VenvPython -m pip install @depList
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to install dev dependencies" }
    Set-Content -Path $DepsStamp -Value $stampContent -NoNewline
}

if ($SyncOnly) {
    Write-Host "==> Dev venv ready at $VenvDir" -ForegroundColor Green
    exit 0
}

# 3. Optionally stop existing running instances (frozen exe or prior dev python)
if ($KillExisting) {
    Get-Process -Name "vii-assistant" -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host "==> Stopping vii-assistant.exe (PID $($_.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and ($_.CommandLine -match 'assistant\.(main|inference\.server)')
    } | ForEach-Object {
        Write-Host "==> Stopping dev assistant.main (PID $($_.ProcessId))..." -ForegroundColor Yellow
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 300
}

# 4. Point PYTHONPATH straight to live WSL source trees
$pythonPaths = @($RepoRoot)
if (Test-Path $SivkitDir) {
    $pythonPaths += $SivkitDir
}
$env:PYTHONPATH = $pythonPaths -join ";"
$env:PYTHONUNBUFFERED = "1"
if (-not $env:QTWEBENGINE_REMOTE_DEBUGGING) {
    $env:QTWEBENGINE_REMOTE_DEBUGGING = "9222"
}

Write-Host "==> Launching Windows vii-assistant from live source" -ForegroundColor Green
Write-Host "    PYTHONPATH: $env:PYTHONPATH"
Write-Host "    WebEngine DevTools: http://localhost:$($env:QTWEBENGINE_REMOTE_DEBUGGING)"

if ($DelayMs -gt 0) {
    Start-Sleep -Milliseconds $DelayMs
}

$pyArgs = @()
if ($DebugPy) {
    Write-Host "    Connecting debugpy to 127.0.0.1:$DebugPort..." -ForegroundColor Cyan
    $pyArgs += @("-m", "debugpy", "--connect", "127.0.0.1:$DebugPort")
}
$pyArgs += @("-m", "assistant.main")
if (-not $NoDebug) {
    $pyArgs += "--debug"
}
if ($ExtraArgs) {
    $pyArgs += $ExtraArgs
}

$isolatedDir = $null
if ($IsolatedConfig) {
    $isolatedDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vii-cfg-" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $isolatedDir | Out-Null
    $env:VII_CONFIG_DIR = $isolatedDir
    Write-Host "    Isolated config: $isolatedDir" -ForegroundColor Yellow
}

if ($Background) {
    $VenvPythonW = Join-Path $VenvDir "Scripts\pythonw.exe"
    $launchExe = if (Test-Path $VenvPythonW) { $VenvPythonW } else { $VenvPython }
    $proc = Start-Process -FilePath $launchExe -ArgumentList $pyArgs -WorkingDirectory $env:USERPROFILE -WindowStyle Hidden -PassThru
    Write-Host "==> Started in background (PID $($proc.Id))" -ForegroundColor Green
    exit 0
}

try {
    & $VenvPython @pyArgs
    exit $LASTEXITCODE
} finally {
    if ($isolatedDir -and (Test-Path $isolatedDir)) {
        Remove-Item -Recurse -Force -Path $isolatedDir -ErrorAction SilentlyContinue
    }
}

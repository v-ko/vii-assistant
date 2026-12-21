<#
.SYNOPSIS
    Build the Vii Assistant Windows frontend (.exe bundle + Inno Setup installer).

.DESCRIPTION
    Creates a local Windows Python 3.13 venv, optionally builds the web UI bundle
    (`assistant/web/_web_app_dist`), runs PyInstaller (`deploy/vii-assistant.spec`),
    and compiles `deploy/vii-assistant.iss` into a Windows installer/uninstaller wizard.

    Safe to invoke directly from a WSL UNC path, e.g.:
        powershell -ExecutionPolicy Bypass -File "\\wsl.localhost\Ubuntu\home\p10\projects\misli\vii-assistant\scripts\build_windows.ps1"

.PARAMETER BuildRoot
    Local Windows directory for the build venv, PyInstaller temp/dist, and installer output.
    Defaults to "$env:LOCALAPPDATA\vii-assistant-build".

.PARAMETER SkipWebBuild
    Skip running `npm ci && npm run build:vii` (use existing `assistant/web/_web_app_dist`).

.PARAMETER SkipInstaller
    Stop after PyInstaller (do not run Inno Setup `ISCC.exe`).

.PARAMETER Fast
    Use fast zip/1 compression for the Inno Setup installer (~15s compile, ~180 MB)
    instead of slow lzma2/ultra64 compression.
#>
[CmdletBinding()]
param(
    [string]$BuildRoot = (Join-Path $env:LOCALAPPDATA "vii-assistant-build"),
    [switch]$SkipWebBuild,
    [switch]$SkipInstaller,
    [switch]$SkipDeps,
    [switch]$NoClean,
    [switch]$Fast
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$SivkitDir = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot "..\sivkit\python"))
$SpecPath = Join-Path $RepoRoot "deploy\vii-assistant.spec"
$IssPath = Join-Path $RepoRoot "deploy\vii-assistant.iss"
$PyprojectPath = Join-Path $RepoRoot "pyproject.toml"
$WebDistDir = Join-Path $RepoRoot "assistant\web\_web_app_dist"

# Read version from pyproject.toml
$AppVersion = "0.1.0"
if (Test-Path $PyprojectPath) {
    $match = Select-String -Path $PyprojectPath -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1
    if ($match) {
        $AppVersion = $match.Matches[0].Groups[1].Value
    }
}

$VenvDir = Join-Path $BuildRoot "venv"
$WorkDir = Join-Path $BuildRoot "work"
$DistRoot = Join-Path $BuildRoot "dist"
$InstallerOutDir = Join-Path $BuildRoot "installer"

New-Item -ItemType Directory -Force -Path $BuildRoot, $WorkDir, $DistRoot, $InstallerOutDir | Out-Null

Write-Host "==> Building Vii Assistant v$AppVersion" -ForegroundColor Cyan
Write-Host "    Repo:      $RepoRoot"
Write-Host "    BuildRoot: $BuildRoot"

# 1. Build web frontend bundle (_web_app_dist)
if (-not $SkipWebBuild) {
    $npm = Get-Command npm -ErrorAction SilentlyContinue
    if ($npm) {
        Write-Host "==> Building web frontend (npm run build:vii)..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            if (-not (Test-Path (Join-Path $RepoRoot "node_modules"))) {
                & npm ci
                if ($LASTEXITCODE -ne 0) { throw "npm ci failed (exit $LASTEXITCODE)" }
            }
            & npm run build:vii
            if ($LASTEXITCODE -ne 0) { throw "npm run build:vii failed (exit $LASTEXITCODE)" }
        } finally {
            Pop-Location
        }
    } elseif ($RepoRoot -match '^\\\\wsl(?:\.localhost|\$)\\([^\\]+)\\(.+)$') {
        $wslDistro = $Matches[1]
        $wslRepoPath = "/" + ($Matches[2] -replace '\\', '/')
        $wslExe = Get-Command wsl.exe -ErrorAction SilentlyContinue
        if ($wslExe) {
            Write-Host "==> Building web frontend via WSL ($wslDistro)..." -ForegroundColor Cyan
            $wslCmd = 'export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"; cd "$1" && if command -v mise >/dev/null 2>&1; then mise exec node -- npm run build:vii; else npm run build:vii; fi'
            & wsl.exe -d $wslDistro -e bash -lc $wslCmd -- $wslRepoPath
            if ($LASTEXITCODE -ne 0) { throw "WSL web frontend build failed (exit $LASTEXITCODE)" }
        } elseif (Test-Path $WebDistDir) {
            Write-Warning "npm and wsl.exe not found on PATH; reusing existing $WebDistDir."
        } else {
            Write-Warning "npm not found on PATH and $WebDistDir does not exist."
        }
    } elseif (Test-Path $WebDistDir) {
        Write-Warning "npm not found on PATH; reusing existing $WebDistDir."
    } else {
        Write-Warning "npm not found on PATH and $WebDistDir does not exist. Web pages (/sessions/, /phone-link/) will not be bundled until you run 'npm ci && npm run build:vii' with Node 24."
    }
}

# 2. Create/update Python 3.13 build venv on fast local disk
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$uv = Get-Command uv -ErrorAction SilentlyContinue

# If an existing venv was created with Python < 3.13, recreate it
if (Test-Path $VenvPython) {
    $verOut = & $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if (-not $verOut -or ([version]$verOut -lt [version]"3.13")) {
        Write-Warning "Existing venv uses Python $verOut (< 3.13); recreating..."
        Remove-Item -Recurse -Force $VenvDir
    }
}

# Stage sivkit/python onto local disk (no .git parent) so setuptools-scm doesn't
# invoke Windows git against \\wsl.localhost (which fails dubious-ownership inside uv's isolated build)
$StagedSivkitDir = $null
if (Test-Path $SivkitDir) {
    $StagedSivkitDir = Join-Path $BuildRoot "src\sivkit"
    if (Test-Path $StagedSivkitDir) {
        Remove-Item -Recurse -Force $StagedSivkitDir
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $StagedSivkitDir -Parent) | Out-Null
    Copy-Item -Recurse -Force $SivkitDir $StagedSivkitDir
}

$PyInstallerExe = Join-Path $VenvDir "Scripts\pyinstaller.exe"
$CanSkipDeps = $SkipDeps -and (Test-Path $VenvPython) -and (Test-Path $PyInstallerExe)

if ($CanSkipDeps) {
    Write-Host "==> Skipping dependency reinstall (-SkipDeps; reusing $VenvDir)..." -ForegroundColor Cyan
} elseif ($uv) {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "==> Creating Python 3.13 build venv with uv..." -ForegroundColor Cyan
        & uv venv $VenvDir --python 3.13
        if ($LASTEXITCODE -ne 0) { throw "uv venv failed" }
    }
    Write-Host "==> Installing dependencies + PyInstaller via uv..." -ForegroundColor Cyan
    $installArgs = @("pip", "install", "--python", $VenvPython, "--reinstall-package", "sivkit", "--reinstall-package", "vii-assistant")
    if ($StagedSivkitDir) {
        $installArgs += $StagedSivkitDir
    }
    $installArgs += @("${RepoRoot}[inference-local]", "pyinstaller")
    & uv @installArgs
    if ($LASTEXITCODE -ne 0) { throw "uv pip install failed" }
} else {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "==> Creating Python 3.13 build venv..." -ForegroundColor Cyan
        $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($pyLauncher) {
            & py -3.13 -m venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.13 is required. Easiest fix: run 'winget install astral-sh.uv' (restart PowerShell) and re-run this script."
        }
        $verOut = & $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if (-not $verOut -or ([version]$verOut -lt [version]"3.13")) {
            Remove-Item -Recurse -Force $VenvDir
            throw "Found Python $verOut, but vii-assistant requires Python >= 3.13. Run 'winget install astral-sh.uv' (or install Python 3.13), restart PowerShell, and re-run."
        }
    }
    Write-Host "==> Installing dependencies + PyInstaller via pip..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    if ($StagedSivkitDir) {
        & $VenvPython -m pip install --force-reinstall --no-deps $StagedSivkitDir
        if ($LASTEXITCODE -ne 0) { throw "sivkit pip install failed" }
    }
    & $VenvPython -m pip install --force-reinstall "${RepoRoot}[inference-local]" pyinstaller
    if ($LASTEXITCODE -ne 0) { throw "vii-assistant pip install failed" }
}

# Smoke-check core imports in the build venv before running PyInstaller
if ($StagedSivkitDir) {
    $env:VII_SIVKIT_SRC = $StagedSivkitDir
    $env:PYTHONPATH = "$RepoRoot;$StagedSivkitDir"
} else {
    $env:PYTHONPATH = $RepoRoot
}
Write-Host "==> Verifying build venv imports..." -ForegroundColor Cyan
& $VenvPython -c "import sivkit, sivkit.updater, sivkit.storage.starlette_sync, sivkit.libs.action, sivkit.platform.qt_widgets.qt_main_loop, fastapi, uvicorn, onnxruntime, PySide6.QtWebEngineQuick, assistant.app.init_app, assistant.inference.server; print('Imports OK:', sivkit.__file__)"
if ($LASTEXITCODE -ne 0) { throw "Build venv import check failed" }

# 2b. Stamp assistant/_build_info.json from .git/HEAD (no Windows git.exe on UNC paths)
$BuildInfoPath = Join-Path $RepoRoot "assistant\_build_info.json"
$StampedUpdateUrl = if ($env:VII_UPDATE_URL) { $env:VII_UPDATE_URL } else { "http://127.0.0.1:4199/updates/vii-assistant/latest.json" }
Write-Host "==> Stamping build provenance ($BuildInfoPath)..." -ForegroundColor Cyan
& $VenvPython -c "from pathlib import Path; from sivkit.updater import read_git_head, write_build_info; sha, br = read_git_head(Path(r'$RepoRoot')); info = write_build_info(Path(r'$BuildInfoPath'), version=r'$AppVersion', commit=sha, branch=br, update_url=r'$StampedUpdateUrl'); print('Stamped:', info.version, info.short_commit, info.branch)"
if ($LASTEXITCODE -ne 0) { throw "Failed to stamp _build_info.json" }

# 3. Stop any running vii-assistant.exe from DistRoot (otherwise Windows locks .pyd/.dll files)
Get-Process -Name "vii-assistant" -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -and $_.Path.StartsWith($DistRoot, [System.StringComparison]::OrdinalIgnoreCase)
} | ForEach-Object {
    Write-Host "==> Stopping running $($_.Path) (PID $($_.Id))..." -ForegroundColor Yellow
    Stop-Process -Id $_.Id -Force
}

# 4. Run PyInstaller (--onedir)
Write-Host "==> Running PyInstaller..." -ForegroundColor Cyan
$pyiArgs = @("--noconfirm", "--workpath", $WorkDir, "--distpath", $DistRoot)
if (-not $NoClean) {
    $pyiArgs = @("--clean") + $pyiArgs
}
$pyiArgs += $SpecPath
& $PyInstallerExe @pyiArgs
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit $LASTEXITCODE)" }

$AppDistDir = Join-Path $DistRoot "vii-assistant"

# Write patchable bundle marker (used by `install_windows.ps1 -Patch` to detect
# whether an existing install can be fast-patched via robocopy or needs a rebuild).
$fpParts = @()
foreach ($fpFile in @(
    (Join-Path $RepoRoot "pyproject.toml"),
    (Join-Path $SivkitDir "pyproject.toml"),
    (Join-Path $RepoRoot "deploy\vii-assistant.spec"),
    (Join-Path $RepoRoot "deploy\pyinstaller_entry.py")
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
    $bundleFingerprint = ([System.BitConverter]::ToString($sha256.ComputeHash($fpBytes)) -replace '-', '').ToLowerInvariant()
} finally {
    $sha256.Dispose()
}
$patchMarkerPath = Join-Path $AppDistDir "_internal\.patchable.json"
$patchMarkerJson = (@{ schema = 1; fingerprint = $bundleFingerprint } | ConvertTo-Json -Compress)
[System.IO.File]::WriteAllText($patchMarkerPath, $patchMarkerJson, [System.Text.UTF8Encoding]::new($false))

Write-Host "==> App bundle ready: $AppDistDir\vii-assistant.exe" -ForegroundColor Green

if ($SkipInstaller) {
    exit 0
}

# 4. Compile Inno Setup installer wizard
$Iscc = Get-Command ISCC.exe -ErrorAction SilentlyContinue
if (-not $Iscc) {
    $candidates = @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) {
            $Iscc = Get-Item $c
            break
        }
    }
}

if (-not $Iscc) {
    Write-Warning "Inno Setup 6 (ISCC.exe) not found. Install it with:"
    Write-Host "    winget install JRSoftware.InnoSetup" -ForegroundColor Yellow
    Write-Host "Then re-run this script to generate the installer wizard."
    exit 0
}

$IsccPath = if ($Iscc -is [System.Management.Automation.CommandInfo]) { $Iscc.Source } else { $Iscc.FullName }
$isccArgs = @(
    "/DAppVersion=$AppVersion",
    "/DDistDir=$AppDistDir",
    "/DOutputDir=$InstallerOutDir"
)
if ($Fast) {
    $isccArgs += @("/DCompressionMode=zip/1", "/DSolidComp=no")
}
$isccArgs += $IssPath
Write-Host "==> Building Windows installer with Inno Setup ($IsccPath)..." -ForegroundColor Cyan
& $IsccPath @isccArgs
if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed (exit $LASTEXITCODE)" }

$SetupExe = Join-Path $InstallerOutDir "vii-assistant-setup-$AppVersion.exe"
Write-Host ""
Write-Host "==> Installer ready: $SetupExe" -ForegroundColor Green

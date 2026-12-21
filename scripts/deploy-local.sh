#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH:/mnt/c/Windows/System32/WindowsPowerShell/v1.0:/mnt/c/Windows/System32"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

OLD_HEAD="$(git rev-parse HEAD)"
BRANCH="$(git symbolic-ref --short HEAD 2>/dev/null || true)"
UPSTREAM="$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)"

if [[ -n "$UPSTREAM" ]]; then
    git fetch --quiet "${UPSTREAM%%/*}" "${UPSTREAM#*/}" || true
    BEHIND="$(git rev-list --count "HEAD..$UPSTREAM" 2>/dev/null || echo 0)"
    if [[ "$BEHIND" -gt 0 ]]; then
        if [[ -n "$(git status --porcelain)" && "${SIVKIT_ALLOW_DIRTY:-0}" != "1" ]]; then
            echo "Refusing to pull: working tree has uncommitted changes." >&2
            exit 2
        fi
        git pull --ff-only
    fi
fi

NEW_HEAD="$(git rev-parse HEAD)"
WEB_DIST="$REPO_DIR/assistant/web/_web_app_dist/sessions/index.html"

NEED_WEB_BUILD=0
NEED_INFERENCE_RESTART=0

if [[ ! -f "$WEB_DIST" || "${FORCE_BUILD:-0}" == "1" ]]; then
    NEED_WEB_BUILD=1
fi

if [[ "$OLD_HEAD" != "$NEW_HEAD" ]]; then
    CHANGED_FILES="$(git diff --name-only "$OLD_HEAD" "$NEW_HEAD")"
    if printf '%s\n' "$CHANGED_FILES" | grep -q '^web-app/'; then
        NEED_WEB_BUILD=1
    fi
    if printf '%s\n' "$CHANGED_FILES" | grep -q '^assistant/inference/'; then
        NEED_INFERENCE_RESTART=1
    fi
else
    if [[ -n "$(git status --porcelain -- web-app/)" ]]; then
        NEED_WEB_BUILD=1
    fi
fi

if [[ "$NEED_WEB_BUILD" == "1" ]]; then
    echo "Building Vii web frontend (npm run build:vii)..."
    export PATH="$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"
    if command -v mise >/dev/null 2>&1; then
        mise exec node -- npm run build:vii
    else
        npm run build:vii
    fi
fi

if [[ "$NEED_INFERENCE_RESTART" == "1" ]] && command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files vii-inference.service >/dev/null 2>&1; then
    echo "Restarting vii-inference.service..."
    systemctl --user restart vii-inference.service || true
fi

# Determine Windows deployment target:
#   patch     -> ~3-5s robocopy sync of assistant/agents/sivkit + _build_info.json into installed
#                vii-assistant.exe/_internal/ (auto-falls back to `direct` if deps/spec changed)
#   direct    -> PyInstaller rebuild + robocopy directly to %LOCALAPPDATA%\Programs\Vii Assistant (skips Inno Setup)
#   dev       -> restart live-source Windows dev runner via vii-run-dev (~2s)
#   installer -> full PyInstaller + Inno Setup installer rebuild
# Override via CLI flags (--patch / --direct / --dev / --installer / --force-deps / --clean)
# or env vars: VII_DEPLOY_MODE, VII_ASSISTANT_DEPLOY_ARGS
DEPLOY_MODE="${VII_DEPLOY_MODE:-auto}"
FORCE_DEPS="${VII_FORCE_DEPS:-0}"
CLEAN_BUILD="${VII_CLEAN_BUILD:-0}"
EXTRA_INSTALL_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --patch) DEPLOY_MODE="patch"; shift ;;
        --dev) DEPLOY_MODE="dev"; shift ;;
        --direct) DEPLOY_MODE="direct"; shift ;;
        --installer) DEPLOY_MODE="installer"; shift ;;
        --force-deps) FORCE_DEPS="1"; shift ;;
        --clean) CLEAN_BUILD="1"; shift ;;
        *) EXTRA_INSTALL_ARGS+=("$1"); shift ;;
    esac
done

NEED_DEPS_SYNC=0
if [[ "$FORCE_DEPS" == "1" ]]; then
    NEED_DEPS_SYNC=1
elif [[ "$OLD_HEAD" != "$NEW_HEAD" ]] && printf '%s\n' "${CHANGED_FILES:-}" | grep -q '^pyproject\.toml$'; then
    NEED_DEPS_SYNC=1
fi

if [[ "$DEPLOY_MODE" == "auto" ]] && command -v powershell.exe >/dev/null 2>&1; then
    if powershell.exe -NoProfile -Command 'if ((Get-Process -Name "vii-assistant" -ErrorAction SilentlyContinue) -or (Test-Path "$env:LOCALAPPDATA\Programs\Vii Assistant\vii-assistant.exe")) { exit 0 } else { exit 1 }' >/dev/null 2>&1; then
        DEPLOY_MODE="patch"
    else
        DEPLOY_MODE="dev"
    fi
fi

if command -v powershell.exe >/dev/null 2>&1; then
    if [[ "$DEPLOY_MODE" == "installer" ]]; then
        echo "Rebuilding and reinstalling frozen Windows Vii Assistant (full installer)..."
        "$SCRIPT_DIR/install_windows.sh" --skip-web "${EXTRA_INSTALL_ARGS[@]}"
    elif [[ "$DEPLOY_MODE" == "patch" ]]; then
        echo "Fast-patching installed Windows Vii Assistant (--patch)..."
        PATCH_ARGS=(--patch --skip-web)
        if [[ "$NEED_DEPS_SYNC" != "1" ]]; then
            PATCH_ARGS+=(--skip-deps)
        fi
        if [[ "$CLEAN_BUILD" != "1" ]]; then
            PATCH_ARGS+=(--no-clean)
        fi
        "$SCRIPT_DIR/install_windows.sh" "${PATCH_ARGS[@]}" "${EXTRA_INSTALL_ARGS[@]}"
    elif [[ "$DEPLOY_MODE" == "direct" ]]; then
        echo "Rebuilding and syncing frozen Windows Vii Assistant (--direct)..."
        DIRECT_ARGS=(--direct --skip-web)
        if [[ "$NEED_DEPS_SYNC" != "1" ]]; then
            DIRECT_ARGS+=(--skip-deps)
        fi
        if [[ "$CLEAN_BUILD" != "1" ]]; then
            DIRECT_ARGS+=(--no-clean)
        fi
        "$SCRIPT_DIR/install_windows.sh" "${DIRECT_ARGS[@]}" "${EXTRA_INSTALL_ARGS[@]}"
    else
        echo "Restarting Windows dev Vii Assistant via vii-run-dev..."
        "$SCRIPT_DIR/vii-run-dev" -Background "${EXTRA_INSTALL_ARGS[@]}"
    fi
else
    echo "powershell.exe not available; skipped Windows restart."
fi

echo "Deployed vii-assistant ($BRANCH @ ${NEW_HEAD:0:7}, mode=$DEPLOY_MODE)."

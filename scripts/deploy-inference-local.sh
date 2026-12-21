#!/usr/bin/env bash
set -euo pipefail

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

if [[ "$OLD_HEAD" != "$NEW_HEAD" ]]; then
    if git diff --name-only "$OLD_HEAD" "$NEW_HEAD" | grep -q '^pyproject\.toml$'; then
        INF_BIN="$(readlink -f "$HOME/.local/bin/vii-inference" 2>/dev/null || command -v vii-inference || true)"
        if [[ -n "$INF_BIN" ]]; then
            PIP_BIN="$(dirname "$INF_BIN")/pip"
            if [[ -x "$PIP_BIN" ]]; then
                echo "Refreshing editable vii-assistant package via $PIP_BIN..."
                "$PIP_BIN" install -e "$REPO_DIR" --no-build-isolation --no-deps
            fi
        fi
    fi
fi

if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files vii-inference.service >/dev/null 2>&1; then
    echo "Restarting vii-inference.service..."
    systemctl --user restart vii-inference.service
fi

echo "Deployed vii-inference ($BRANCH @ ${NEW_HEAD:0:7})."

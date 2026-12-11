#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
UNIT_SRC="$REPO_DIR/deploy/vii-inference.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_DST="$UNIT_DIR/vii-inference.service"

if [[ ! -f "$UNIT_SRC" ]]; then
    echo "Missing unit file: $UNIT_SRC" >&2
    exit 1
fi

if [[ ! -x "$HOME/.local/bin/vii-inference" ]]; then
    echo "Warning: $HOME/.local/bin/vii-inference is missing or not executable." >&2
    echo "Install vii-assistant into user Python (or symlink your venv binary to ~/.local/bin/vii-inference) first." >&2
    exit 1
fi

mkdir -p "$UNIT_DIR"
ln -sfn "$UNIT_SRC" "$UNIT_DST"

if command -v loginctl >/dev/null 2>&1; then
    linger_state="$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || true)"
    if [[ "$linger_state" != "yes" ]]; then
        if ! loginctl enable-linger "$USER" 2>/dev/null; then
            echo "Note: could not enable linger without privileges; run: sudo loginctl enable-linger $USER" >&2
        fi
    fi
fi

systemctl --user daemon-reload
systemctl --user enable vii-inference.service
systemctl --user restart vii-inference.service
systemctl --user --no-pager status vii-inference.service

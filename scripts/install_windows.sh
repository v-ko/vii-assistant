#!/usr/bin/env bash
# Build and install Vii Assistant on Windows from WSL, and link `vii-run-dev` on both WSL & Windows.
#
# Usage:
#   scripts/install_windows.sh                 # Fast build + silent Windows install + vii-run-dev
#   scripts/install_windows.sh --dev-only      # Only sync Windows dev venv + install vii-run-dev (seconds)
#   scripts/install_windows.sh --release       # Full LZMA2 release build + silent install
#   scripts/install_windows.sh --skip-web      # Skip npm web rebuild
#   scripts/install_windows.sh --no-launch     # Don't launch after install
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIN_INSTALL_PS1="$(wslpath -w "$SCRIPT_DIR/install_windows.ps1")"

# Link WSL `vii-run-dev` into ~/.local/bin
mkdir -p "$HOME/.local/bin"
ln -sfn "$SCRIPT_DIR/vii-run-dev" "$HOME/.local/bin/vii-run-dev"
echo "==> Linked WSL command: $HOME/.local/bin/vii-run-dev -> $SCRIPT_DIR/vii-run-dev"

PS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev-only|-DevOnly)
      PS_ARGS+=("-DevOnly")
      shift
      ;;
    --patch|-Patch)
      PS_ARGS+=("-Patch")
      shift
      ;;
    --direct|-Direct)
      PS_ARGS+=("-Direct")
      shift
      ;;
    --skip-deps|-SkipDeps)
      PS_ARGS+=("-SkipDeps")
      shift
      ;;
    --no-clean|-NoClean)
      PS_ARGS+=("-NoClean")
      shift
      ;;
    --release|-Release)
      PS_ARGS+=("-Release")
      shift
      ;;
    --skip-web|--skip-web-build|-SkipWebBuild)
      PS_ARGS+=("-SkipWebBuild")
      shift
      ;;
    --desktop-icon|-DesktopIcon)
      PS_ARGS+=("-DesktopIcon")
      shift
      ;;
    --autostart|-Autostart)
      PS_ARGS+=("-Autostart")
      shift
      ;;
    --interactive|-Interactive)
      PS_ARGS+=("-Interactive")
      shift
      ;;
    --no-launch|-NoLaunch)
      PS_ARGS+=("-NoLaunch")
      shift
      ;;
    --help|-h)
      sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      PS_ARGS+=("$1")
      shift
      ;;
  esac
done

cd /mnt/c
exec powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$WIN_INSTALL_PS1" "${PS_ARGS[@]}"

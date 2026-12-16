#!/usr/bin/env bash
# Run Windows Python (from the lightweight Windows dev/test venv) directly from WSL
# against the live WSL vii-assistant and sivkit/python source trees.
#
# Usage:
#   scripts/win_python.sh -c "import assistant; print(assistant.__file__)"
#   scripts/win_python.sh --isolated-config -m pytest tests/test_local_inference.py
#   scripts/win_python.sh --isolated-config path/to/smoke_test.py
set -euo pipefail

ISOLATED_CONFIG=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --isolated-config)
      ISOLATED_CONFIG=1
      shift
      ;;
    --help|-h)
      sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SIVKIT_PY="$(cd "$REPO_ROOT/.." && pwd)/sivkit/python"

# Resolve Windows %LOCALAPPDATA% from /mnt/c to avoid UNC CWD warnings
WIN_LOCALAPPDATA="$(cd /mnt/c && cmd.exe /c "echo %LOCALAPPDATA%" 2>/dev/null | tr -d '\r\n')"
if [[ -z "$WIN_LOCALAPPDATA" || "$WIN_LOCALAPPDATA" == "%LOCALAPPDATA%" ]]; then
  echo "error: could not resolve Windows %LOCALAPPDATA% via WSL interop" >&2
  exit 1
fi
WSL_LOCALAPPDATA="$(wslpath -u "$WIN_LOCALAPPDATA")"

if [[ -n "${VII_WIN_VENV:-}" ]]; then
  if [[ "$VII_WIN_VENV" == /* ]]; then
    WIN_PYTHON="$VII_WIN_VENV/Scripts/python.exe"
  else
    WIN_PYTHON="$(wslpath -u "$VII_WIN_VENV")/Scripts/python.exe"
  fi
else
  WIN_PYTHON="$WSL_LOCALAPPDATA/vii-assistant-dev/venv/Scripts/python.exe"
fi

if [[ ! -x "$WIN_PYTHON" ]]; then
  echo "error: Windows dev venv python not found at: $WIN_PYTHON" >&2
  echo "Bootstrap it once with: cd /mnt/c && powershell.exe -NoProfile -ExecutionPolicy Bypass -File '$(wslpath -w "$REPO_ROOT/scripts/dev_windows.ps1")'" >&2
  exit 1
fi

WIN_REPO="$(wslpath -w "$REPO_ROOT")"
WIN_PYTHONPATH="$WIN_REPO"
if [[ -d "$SIVKIT_PY" ]]; then
  WIN_PYTHONPATH="$WIN_PYTHONPATH;$(wslpath -w "$SIVKIT_PY")"
fi

TMP_CFG_WSL=""
cleanup() {
  if [[ -n "$TMP_CFG_WSL" && -d "$TMP_CFG_WSL" ]]; then
    rm -rf "$TMP_CFG_WSL"
  fi
}
trap cleanup EXIT

WSLENV_PARTS=("PYTHONPATH/w" "PYTHONUNBUFFERED/w")

if [[ "$ISOLATED_CONFIG" -eq 1 ]]; then
  mkdir -p "$WSL_LOCALAPPDATA/Temp"
  TMP_CFG_WSL="$(mktemp -d "$WSL_LOCALAPPDATA/Temp/vii-cfg-XXXXXX")"
  export VII_CONFIG_DIR="$(wslpath -w "$TMP_CFG_WSL")"
  WSLENV_PARTS+=("VII_CONFIG_DIR/w")
elif [[ -n "${VII_CONFIG_DIR:-}" ]]; then
  if [[ "$VII_CONFIG_DIR" == /* ]]; then
    export VII_CONFIG_DIR="$(wslpath -w "$VII_CONFIG_DIR")"
  fi
  WSLENV_PARTS+=("VII_CONFIG_DIR/w")
fi

for var in VII_RUNTIMES_DIR VII_MODELS_DIR; do
  val="${!var:-}"
  if [[ -n "$val" ]]; then
    if [[ "$val" == /* ]]; then
      export "$var=$(wslpath -w "$val")"
    fi
    WSLENV_PARTS+=("${var}/w")
  fi
done

for var in VII_ASSISTANT_SERVER LOGLEVEL QT_QPA_PLATFORM; do
  if [[ -n "${!var:-}" ]]; then
    WSLENV_PARTS+=("${var}/w")
  fi
done

EXTRA_WSLENV="$(IFS=:; echo "${WSLENV_PARTS[*]}")"
if [[ -n "${WSLENV:-}" ]]; then
  export WSLENV="${WSLENV}:${EXTRA_WSLENV}"
else
  export WSLENV="$EXTRA_WSLENV"
fi

export PYTHONPATH="$WIN_PYTHONPATH"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

cd /mnt/c
if [[ -n "$TMP_CFG_WSL" ]]; then
  rc=0
  "$WIN_PYTHON" "$@" || rc=$?
  exit "$rc"
else
  exec "$WIN_PYTHON" "$@"
fi

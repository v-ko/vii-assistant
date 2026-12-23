"""Deployment constants resolved at import time."""

import os
import sys
from pathlib import Path

try:
    from PySide6.QtCore import QCoreApplication, QStandardPaths
except ImportError:
    QCoreApplication = None  # type: ignore[assignment]
    QStandardPaths = None  # type: ignore[assignment]

from assistant.paths import (
    APP_DISPLAY_NAME,
    APP_NAMESPACE,
    resolve_cache_dir,
    resolve_data_dir,
)

APP_NAME = APP_NAMESPACE

if QCoreApplication is not None and not QCoreApplication.applicationName():
    QCoreApplication.setApplicationName(APP_NAME)

# Root directory for bundled resources (repo root in dev, sys._MEIPASS when frozen)
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
PACKAGE_DIR = (
    BUNDLE_ROOT / "assistant"
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)

# Load .env from project root (sibling of this package, or next to executable when frozen)
_ENV_FILE = (
    Path(sys.executable).resolve().parent / ".env"
    if getattr(sys, "frozen", False)
    else BUNDLE_ROOT / ".env"
)
if _ENV_FILE.is_file():
    for _line in _ENV_FILE.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _key, _, _val = _line.partition("=")
        os.environ.setdefault(_key.strip(), _val.strip())

DEFAULT_SERVER_URL = "http://localhost:8008"

INFERENCE_HTTP_BASE = (
    os.environ.get("VII_ASSISTANT_SERVER", DEFAULT_SERVER_URL).strip()
    or DEFAULT_SERVER_URL
).rstrip("/")

# Derive websocket URL from HTTP base
INFERENCE_WS_URL = (
    INFERENCE_HTTP_BASE.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
    + "/ws/context"
)

# App data & cache paths (honor VII_DATA_DIR / VII_CACHE_DIR when set, else Qt standard locations
# when PySide6 is installed, falling back to pure-stdlib assistant.paths for headless inference)
APP_DATA_DIR = (
    resolve_data_dir()
    if os.environ.get("VII_DATA_DIR", "").strip() or QStandardPaths is None
    else Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    )
)
CACHE_DIR = (
    resolve_cache_dir()
    if os.environ.get("VII_CACHE_DIR", "").strip() or QStandardPaths is None
    else Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    )
)
LOGS_DIR = APP_DATA_DIR / "logs"
RECORDINGS_DIR = APP_DATA_DIR / "transcription_recordings"
CHAT_BLOBS_DIR = APP_DATA_DIR / "chat_blobs"
MAX_SAVED_RECORDINGS = 100

# Experiment configs (project root level)
EXPERIMENTS_DIR = BUNDLE_ROOT / "experiments"

# vii's web page build (`npm run build:vii` at the repo root)
WEB_APP_DIST = PACKAGE_DIR / "web" / "_web_app_dist"

# Experiment run outputs (results, sample images, stats)
EXPERIMENT_RESULTS_DIR = Path.home() / "vii" / "experiments"

# Agents directory (project root level)
AGENTS_DIR = BUNDLE_ROOT / "agents"

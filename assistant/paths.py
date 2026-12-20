"""Canonical XDG/platform directory resolution for the ``vii`` namespace.

Pure-stdlib module (no PySide6 import) so lightweight entry points such as
``vii-inference``, ``vii-acp``, and CLI ``--command`` dispatch share the exact
same paths as the desktop GUI without paying Qt startup cost.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAMESPACE = "vii"
APP_DISPLAY_NAME = "Vii"


def resolve_config_dir() -> Path:
    """Return the config directory (default ``~/.config/vii``), honoring ``VII_CONFIG_DIR``."""
    override = os.environ.get("VII_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / APP_NAMESPACE
    return Path.home() / ".config" / APP_NAMESPACE


def resolve_data_dir(platform: str | None = None) -> Path:
    """Return the app data directory (default ``~/.local/share/vii``), honoring ``VII_DATA_DIR``."""
    override = os.environ.get("VII_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    plat = platform or sys.platform
    if plat == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / APP_NAMESPACE
    elif plat == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAMESPACE
    else:
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        if xdg:
            return Path(xdg).expanduser() / APP_NAMESPACE
    return Path.home() / ".local" / "share" / APP_NAMESPACE


def resolve_cache_dir(platform: str | None = None) -> Path:
    """Return the cache directory (default ``~/.cache/vii``), honoring ``VII_CACHE_DIR``."""
    override = os.environ.get("VII_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    plat = platform or sys.platform
    if plat == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / APP_NAMESPACE / "cache"
    elif plat == "darwin":
        return Path.home() / "Library" / "Caches" / APP_NAMESPACE
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg:
            return Path(xdg).expanduser() / APP_NAMESPACE
    return Path.home() / ".cache" / APP_NAMESPACE


CONFIG_DIR = resolve_config_dir()
DATA_DIR = resolve_data_dir()
CACHE_DIR = resolve_cache_dir()

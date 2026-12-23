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
LEGACY_APP_NAMESPACE = "vii-assistant"
APP_DISPLAY_NAME = "Vii"


def _resolve_config_dir_for(namespace: str) -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / namespace
    return Path.home() / ".config" / namespace


def resolve_config_dir() -> Path:
    """Return the config directory (default ``~/.config/vii``), honoring ``VII_CONFIG_DIR``."""
    override = os.environ.get("VII_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return _resolve_config_dir_for(APP_NAMESPACE)


def resolve_legacy_config_dir() -> Path:
    """Return the pre-consolidation config directory (``~/.config/vii-assistant``)."""
    return _resolve_config_dir_for(LEGACY_APP_NAMESPACE)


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


def _resolve_cache_dir_for(namespace: str, platform: str | None = None) -> Path:
    plat = platform or sys.platform
    if plat == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return Path(local_app_data) / namespace / "cache"
    elif plat == "darwin":
        return Path.home() / "Library" / "Caches" / namespace
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg:
            return Path(xdg).expanduser() / namespace
    return Path.home() / ".cache" / namespace


def resolve_cache_dir(platform: str | None = None) -> Path:
    """Return the cache directory (default ``~/.cache/vii``), honoring ``VII_CACHE_DIR``."""
    override = os.environ.get("VII_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return _resolve_cache_dir_for(APP_NAMESPACE, platform=platform)


def resolve_legacy_cache_dir(platform: str | None = None) -> Path:
    """Return the pre-consolidation cache directory (``~/.cache/vii-assistant``)."""
    return _resolve_cache_dir_for(LEGACY_APP_NAMESPACE, platform=platform)


CONFIG_DIR = resolve_config_dir()
DATA_DIR = resolve_data_dir()
CACHE_DIR = resolve_cache_dir()

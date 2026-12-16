"""Persistence adapter for AppConfig: debounced flush to JSON file.

Attach to an InMemoryStore via add_on_changes_callback.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

from PySide6.QtCore import QTimer
from sivkit.storage.delta import Delta
from sivkit.storage.origin import Origin

log = logging.getLogger(__name__)

def resolve_config_dir() -> Path:
    """Return the config directory, honoring ``VII_CONFIG_DIR`` when set."""
    override = os.environ.get("VII_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "vii-assistant"


CONFIG_DIR = resolve_config_dir()
CONFIG_FILE = CONFIG_DIR / "config.json"
DEBOUNCE_MS = 1000


class ConfigFileAdapter:
    """Debounced JSON persistence for the config InMemoryStore."""

    def __init__(self, store) -> None:
        self._store = store
        self._debounce_timer = QTimer()
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(DEBOUNCE_MS)
        self._debounce_timer.timeout.connect(self._flush)

    def on_store_changed(self, delta: Delta, origin: Origin | None = None) -> None:
        """Callback for InMemoryStore.add_on_changes_callback."""
        self._debounce_timer.start()

    def _flush(self) -> None:
        """Write current config to disk."""
        entity = self._store.find_one(id="app-config")
        if entity is None:
            return

        data = {
            "capture_screen": entity.capture_screen,
            "selected_model": entity.selected_model,
            "max_new_tokens": entity.max_new_tokens,
            "transcription": entity.transcription,
            "phone": entity.phone,
            "agent_defaults": entity.agent_defaults,
            "inference_server_url": entity.inference_server_url,
            "hotkeys": getattr(entity, "hotkeys", {}),
        }

        tmp_path: str | None = None
        try:
            CONFIG_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(CONFIG_DIR, 0o700)
            fd, tmp_path = tempfile.mkstemp(
                dir=CONFIG_DIR, prefix=".config.", suffix=".tmp"
            )
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=2)
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.replace(tmp_path, CONFIG_FILE)
            tmp_path = None
        except OSError as e:
            log.error("Failed to write config: %s", e)
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

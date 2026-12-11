"""Persistent per-session storage for Vii ACP threads (plain OpenAI message dicts)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SESSIONS_DIR = (
    Path.home() / ".local" / "share" / "vii-assistant" / "acp-sessions"
)


@dataclass
class AcpSessionData:
    session_id: str
    cwd: str
    model_id: str
    mode_id: str = "chat"
    title: str | None = None
    updated_at: float = field(default_factory=time.time)
    # Plain OpenAI-style chat messages: {"role": "user"|"assistant", "content": ..., "reasoning_content"?: str}
    messages: list[dict[str, Any]] = field(default_factory=list)


class AcpSessionStore:
    """Stores each ACP session atomically as a JSON file."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = Path(root) if root is not None else DEFAULT_SESSIONS_DIR
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in session_id)
        if not safe:
            raise ValueError(f"Invalid session_id: {session_id!r}")
        return self._root / f"{safe}.json"

    def save(self, session: AcpSessionData) -> None:
        session.updated_at = time.time()
        payload: dict[str, Any] = {
            "session_id": session.session_id,
            "cwd": session.cwd,
            "model_id": session.model_id,
            "mode_id": session.mode_id,
            "title": session.title,
            "updated_at": session.updated_at,
            "messages": session.messages,
        }
        target = self._path(session.session_id)
        fd, tmp_name = tempfile.mkstemp(dir=self._root, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load(self, session_id: str) -> AcpSessionData | None:
        target = self._path(session_id)
        if not target.is_file():
            return None
        raw = json.loads(target.read_text(encoding="utf-8"))
        messages = [m for m in (raw.get("messages") or []) if isinstance(m, dict)]
        return AcpSessionData(
            session_id=raw["session_id"],
            cwd=raw.get("cwd", ""),
            model_id=raw.get("model_id", ""),
            mode_id=raw.get("mode_id", "chat"),
            title=raw.get("title"),
            updated_at=float(raw.get("updated_at", 0.0)),
            messages=messages,
        )

    def delete(self, session_id: str) -> bool:
        target = self._path(session_id)
        try:
            target.unlink()
            return True
        except FileNotFoundError:
            return False

    def list_sessions(self) -> list[AcpSessionData]:
        items: list[AcpSessionData] = []
        for path in self._root.glob("*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                items.append(
                    AcpSessionData(
                        session_id=raw["session_id"],
                        cwd=raw.get("cwd", ""),
                        model_id=raw.get("model_id", ""),
                        mode_id=raw.get("mode_id", "chat"),
                        title=raw.get("title"),
                        updated_at=float(raw.get("updated_at", 0.0)),
                        messages=[],
                    )
                )
            except Exception:
                continue
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items

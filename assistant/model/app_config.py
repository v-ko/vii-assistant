from __future__ import annotations

import attrs
from sivkit import Entity, entity_type

from assistant.constants import MAX_SAVED_RECORDINGS
from assistant.services.global_hotkeys import DEFAULT_HOTKEYS

INFERENCE_SERVER_MODES = ("local", "remote")
DEFAULT_INFERENCE_SERVER_MODE = "local"


def normalize_inference_server_mode(mode: str | None, *, fallback_url: str = "") -> str:
    """Normalize persisted inference_server_mode, inferring from URL for legacy configs."""
    cleaned = str(mode or "").strip().lower()
    if cleaned in INFERENCE_SERVER_MODES:
        return cleaned
    return "remote" if fallback_url.strip() else DEFAULT_INFERENCE_SERVER_MODE


@entity_type
class ViiConfig(Entity):
    id: str = "app-config"
    capture_screen: str = ""
    selected_model: str = ""
    max_new_tokens: int = 4096
    transcription: dict = attrs.Factory(
        lambda: {"input_device": "", "max_saved_recordings": MAX_SAVED_RECORDINGS}
    )
    # XMPP account that the phone page logs in with, and the paired phone: the page's TrustedDevice
    # (publicKey, name, pairedAt, lastSeen), or None. new_password is set after a removal, until the
    # page reports that the server uses it.
    phone: dict = attrs.Factory(
        lambda: {
            "service": "",
            "account": "",
            "password": "",
            "device": None,
            "auto_listen": False,
        }
    )
    # Remembered default backend/provider/model/effort/workspace for new agent chats
    # (shared between desktop /sessions/ and the phone app via synced AgentSettings).
    agent_defaults: dict = attrs.Factory(dict)
    inference_server_mode: str = DEFAULT_INFERENCE_SERVER_MODE
    inference_server_url: str = ""
    # Windows global hotkey bindings (ignored on Linux where WM shortcuts invoke --command).
    hotkeys: dict = attrs.Factory(lambda: dict(DEFAULT_HOTKEYS))

    @property
    def input_device(self) -> str:
        return self.transcription.get("input_device", "")

    @input_device.setter
    def input_device(self, value: str) -> None:
        self.transcription = {**self.transcription, "input_device": value}

    @property
    def max_saved_recordings(self) -> int:
        raw = self.transcription.get("max_saved_recordings", MAX_SAVED_RECORDINGS)
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return MAX_SAVED_RECORDINGS

    @max_saved_recordings.setter
    def max_saved_recordings(self, value: int) -> None:
        self.transcription = {
            **self.transcription,
            "max_saved_recordings": max(0, int(value)),
        }

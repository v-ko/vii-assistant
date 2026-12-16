from __future__ import annotations

import attrs
from sivkit import Entity, entity_type

from assistant.services.global_hotkeys import DEFAULT_HOTKEYS


@entity_type
class ViiConfig(Entity):
    id: str = "app-config"
    capture_screen: str = ""
    selected_model: str = ""
    max_new_tokens: int = 4096
    transcription: dict = attrs.Factory(lambda: {"input_device": ""})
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
    inference_server_url: str = ""
    # Windows global hotkey bindings (ignored on Linux where WM shortcuts invoke --command).
    hotkeys: dict = attrs.Factory(lambda: dict(DEFAULT_HOTKEYS))

    @property
    def input_device(self) -> str:
        return self.transcription.get("input_device", "")

    @input_device.setter
    def input_device(self, value: str) -> None:
        self.transcription = {**self.transcription, "input_device": value}

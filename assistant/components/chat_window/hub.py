"""Desktop chat state hub synchronizing Qt chat state and `/ws/agent-rpc` clients."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from PySide6.QtCore import Qt

from assistant.components.chat_window.actions import (
    set_chat_popped_out,
    set_selected_session,
)
from assistant.components.chat_window.view_state import ChatWindowViewState

log = logging.getLogger(__name__)

DesktopEventSender = Callable[[str, dict[str, Any]], Awaitable[None]]


class DesktopChatHub:
    """Broadcasts `desktop.chat_state` to connected webviews and handles `desktop.*` RPCs."""

    def __init__(
        self,
        chat_state: ChatWindowViewState,
        *,
        open_url_fn: Callable[[str], bool | None] | None = None,
    ) -> None:
        self._chat_state = chat_state
        self._open_url_fn = open_url_fn
        self._senders: dict[str, DesktopEventSender] = {}
        self._state_observers: dict[str, DesktopEventSender] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._chat_state.selectedSessionIdChanged.connect(
            self._on_state_changed, Qt.ConnectionType.DirectConnection
        )
        self._chat_state.poppedOutChanged.connect(
            self._on_state_changed, Qt.ConnectionType.DirectConnection
        )

    def current_state_payload(self) -> dict[str, Any]:
        return {
            "selected_session_id": self._chat_state.selectedSessionId or None,
            "popped_out": bool(self._chat_state.poppedOut),
        }

    def register_sender(self, conn_id: str, sender: DesktopEventSender) -> None:
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        self._senders[conn_id] = sender

    def unregister_sender(self, conn_id: str) -> None:
        self._senders.pop(conn_id, None)

    def register_state_observer(self, conn_id: str, sender: DesktopEventSender) -> None:
        """Register a read-only subscriber (e.g. `/ws/chat-state`) for `desktop.chat_state`."""
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        self._state_observers[conn_id] = sender

    def unregister_state_observer(self, conn_id: str) -> None:
        self._state_observers.pop(conn_id, None)

    def _on_state_changed(self, *_args: Any) -> None:
        if not self._senders and not self._state_observers:
            return
        payload = self.current_state_payload()
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.broadcast_state(payload))
            return
        except RuntimeError:
            pass
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(
                lambda: loop.create_task(self.broadcast_state(payload))
            )

    async def broadcast_state(self, payload: dict[str, Any] | None = None) -> int:
        senders = [*self._senders.values(), *self._state_observers.values()]
        if not senders:
            return 0
        data = payload if payload is not None else self.current_state_payload()
        await asyncio.gather(
            *(sender("desktop.chat_state", data) for sender in senders),
            return_exceptions=True,
        )
        return len(senders)

    async def send_initial_state(self, sender: DesktopEventSender) -> None:
        await sender("desktop.chat_state", self.current_state_payload())

    async def handle_rpc(
        self,
        payload: dict[str, Any],
        *,
        get_session_open_url: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, "invalid_params", "params must be a JSON object")

        if method == "desktop.get_chat_state":
            return {"id": req_id, "result": self.current_state_payload()}

        if method == "desktop.select_session":
            raw_sid = params.get("session_id")
            if raw_sid is not None and not isinstance(raw_sid, str):
                return _rpc_error(
                    req_id, "invalid_params", "session_id must be a string or null"
                )
            set_selected_session(self._chat_state, raw_sid)
            return {"id": req_id, "result": self.current_state_payload()}

        if method == "desktop.set_popped_out":
            raw_pop = params.get("popped_out")
            if not isinstance(raw_pop, bool):
                return _rpc_error(
                    req_id, "invalid_params", "popped_out must be a boolean"
                )
            raw_sid = params.get("session_id")
            if isinstance(raw_sid, str) and raw_sid.strip():
                set_selected_session(self._chat_state, raw_sid)
            set_chat_popped_out(self._chat_state, raw_pop, raise_window=raw_pop)
            return {"id": req_id, "result": self.current_state_payload()}

        if method == "desktop.open_session_external":
            raw_sid = params.get("session_id")
            if not isinstance(raw_sid, str) or not raw_sid.strip():
                return _rpc_error(req_id, "invalid_params", "session_id is required")
            if get_session_open_url is None:
                return _rpc_error(
                    req_id, "internal", "Session URL resolver unavailable"
                )
            try:
                url = get_session_open_url(raw_sid.strip())
            except KeyError as exc:
                return _rpc_error(req_id, "not_found", str(exc))
            except Exception as exc:  # noqa: BLE001
                return _rpc_error(req_id, "internal", str(exc))
            if self._open_url_fn is None:
                return _rpc_error(
                    req_id, "unavailable", "External launcher unavailable"
                )
            opened = self._open_url_fn(url)
            if opened is False:
                return _rpc_error(
                    req_id, "launch_failed", f"Could not open external URL: {url}"
                )
            return {"id": req_id, "result": {"ok": True, "url": url}}

        return _rpc_error(req_id, "invalid_params", f"Unknown desktop RPC: {method}")


def _rpc_error(req_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": req_id, "error": {"code": code, "message": message}}

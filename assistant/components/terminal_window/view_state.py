from __future__ import annotations

import json

from PySide6.QtCore import QObject, Signal
from sivkit.platform.qt_widgets import Property

from assistant.app.view_state import AppViewState
from assistant.web.page_token import PAGE_TOKEN

DEFAULT_SESSIONS_PORT = 51177


class TerminalViewState(QObject):
    """Qt-backed state for the assistant terminal window."""

    visible_changed = Signal(bool)
    output_text_changed = Signal(str)
    sessions_url_changed = Signal(str)

    def __init__(
        self,
        app_state: AppViewState,
        parent: QObject | None = None,
        *,
        sessions_port: int = DEFAULT_SESSIONS_PORT,
    ):
        super().__init__(parent)
        self._visible = False
        self._output_text = ""
        self._sessions_url = f"http://127.0.0.1:{sessions_port}/sessions/"
        self.app_state = app_state
        self.settings = app_state.settings_VS
        self.context_view = app_state.context_VS

    # --- visible ---
    @Property(bool, notify=visible_changed)
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        if self._visible == value:
            return
        self._visible = value
        self.visible_changed.emit(value)

    # --- output_text ---
    @Property(str, notify=output_text_changed)
    def output_text(self) -> str:
        return self._output_text

    @output_text.setter
    def output_text(self, value: str) -> None:
        if self._output_text == value:
            return
        self._output_text = value
        self.output_text_changed.emit(value)

    # --- desktop sessions WebEngineView config ---
    @Property(str, notify=sessions_url_changed)
    def sessionsUrl(self) -> str:
        return self._sessions_url

    def set_sessions_port(self, port: int) -> None:
        url = f"http://127.0.0.1:{port}/sessions/"
        if self._sessions_url == url:
            return
        self._sessions_url = url
        self.sessions_url_changed.emit(url)

    @Property(str, notify=sessions_url_changed)
    def sessionsConfigScript(self) -> str:
        origin = self._sessions_url.removesuffix("/sessions/")
        payload = json.dumps({"apiToken": PAGE_TOKEN})
        return (
            f"if (window.location.origin === {json.dumps(origin)} "
            f"&& window.location.pathname.startsWith('/sessions')) {{"
            f" window.VII_SESSIONS_CONFIG = {payload}; }}"
        )

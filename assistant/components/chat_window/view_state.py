"""Pure reactive view state for Vii's desktop Chat window & shared session selection.

Follows SivKit principles: holds only state and Signals. All mutations go through
synchronous `@action` functions in `actions.py`.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QObject, Signal
from sivkit.platform.qt_widgets import Property

DEFAULT_WINDOW_TITLE = "Vii Chat"
ZOOM_LEVELS: tuple[float, ...] = (
    0.25,
    0.33,
    0.5,
    0.67,
    0.75,
    0.8,
    0.9,
    1.0,
    1.1,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
)
DEFAULT_ZOOM_FACTOR = 1.0
MIN_ZOOM_FACTOR = ZOOM_LEVELS[0]
MAX_ZOOM_FACTOR = ZOOM_LEVELS[-1]


def clamp_zoom_factor(value: float) -> float:
    """Clamp and round a zoom factor into QtWebEngine's supported [0.25, 5.0] range."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return DEFAULT_ZOOM_FACTOR
    if not math.isfinite(numeric):
        return DEFAULT_ZOOM_FACTOR
    clamped = min(MAX_ZOOM_FACTOR, max(MIN_ZOOM_FACTOR, numeric))
    return round(clamped, 4)


class ChatWindowViewState(QObject):
    """Reactive view state shared by TerminalWindow.qml and ChatWindow.qml."""

    poppedOutChanged = Signal(bool)
    selectedSessionIdChanged = Signal(str)
    windowTitleChanged = Signal(str)
    devToolsVisibleChanged = Signal(bool)
    zoomFactorChanged = Signal(float)

    # Imperative shell effects triggered by @action functions
    raiseRequested = Signal()
    zoomFeedbackRequested = Signal(float)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._popped_out: bool = False
        self._selected_session_id: str = ""
        self._window_title: str = DEFAULT_WINDOW_TITLE
        self._dev_tools_visible: bool = False
        self._zoom_factor: float = DEFAULT_ZOOM_FACTOR

    @Property(bool, notify=poppedOutChanged)
    def poppedOut(self) -> bool:
        return self._popped_out

    @poppedOut.setter  # type: ignore[attr-defined]
    def poppedOut(self, value: bool) -> None:
        flag = bool(value)
        if self._popped_out == flag:
            return
        self._popped_out = flag
        self.poppedOutChanged.emit(flag)

    @Property(str, notify=selectedSessionIdChanged)
    def selectedSessionId(self) -> str:
        return self._selected_session_id

    @selectedSessionId.setter  # type: ignore[attr-defined]
    def selectedSessionId(self, value: str) -> None:
        normalized = value.strip() if value else ""
        if self._selected_session_id == normalized:
            return
        self._selected_session_id = normalized
        self.selectedSessionIdChanged.emit(normalized)

    @Property(str, notify=windowTitleChanged)
    def windowTitle(self) -> str:
        return self._window_title

    @windowTitle.setter  # type: ignore[attr-defined]
    def windowTitle(self, value: str) -> None:
        normalized = value.strip() if value and value.strip() else DEFAULT_WINDOW_TITLE
        if self._window_title == normalized:
            return
        self._window_title = normalized
        self.windowTitleChanged.emit(normalized)

    @Property(bool, notify=devToolsVisibleChanged)
    def devToolsVisible(self) -> bool:
        return self._dev_tools_visible

    @devToolsVisible.setter  # type: ignore[attr-defined]
    def devToolsVisible(self, value: bool) -> None:
        flag = bool(value)
        if self._dev_tools_visible == flag:
            return
        self._dev_tools_visible = flag
        self.devToolsVisibleChanged.emit(flag)

    @Property(float, notify=zoomFactorChanged)
    def zoomFactor(self) -> float:
        return self._zoom_factor

    @zoomFactor.setter  # type: ignore[attr-defined]
    def zoomFactor(self, value: float) -> None:
        normalized = clamp_zoom_factor(value)
        if self._zoom_factor == normalized:
            return
        self._zoom_factor = normalized
        self.zoomFactorChanged.emit(normalized)

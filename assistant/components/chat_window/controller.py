"""QML controller, zoom wheel/gesture filter, and QSettings persistence for Vii Chat."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from urllib.parse import urlparse

from PySide6.QtCore import QEvent, QObject, QPointF, QSettings, Qt, QUrl, Slot
from PySide6.QtGui import QDesktopServices, QWindow
from PySide6.QtQuick import QQuickItem

from assistant.components.chat_window.actions import (
    reset_zoom,
    set_chat_popped_out,
    set_zoom_factor,
    toggle_dev_tools,
    update_window_title,
    zoom_in,
    zoom_out,
)
from assistant.components.chat_window.view_state import (
    DEFAULT_ZOOM_FACTOR,
    ChatWindowViewState,
    clamp_zoom_factor,
)
from assistant.components.chat_window.window_geometry import (
    ChatWindowGeometryController,
)

log = logging.getLogger(__name__)

ZOOM_SETTINGS_KEY = "chatWindow/zoomFactor"
WHEEL_STEP_DELTA = 120
WHEEL_RESET_GAP_S = 0.4


def load_saved_zoom_factor(settings: QSettings) -> float:
    """Read and validate the persisted chat zoom factor."""
    raw = settings.value(ZOOM_SETTINGS_KEY)
    if raw is None:
        return DEFAULT_ZOOM_FACTOR
    return clamp_zoom_factor(raw)


def save_zoom_factor(settings: QSettings, zoom_factor: float) -> None:
    """Persist the chat zoom factor into QSettings."""
    settings.setValue(ZOOM_SETTINGS_KEY, f"{clamp_zoom_factor(zoom_factor):.4f}")


class ChatWindowZoomFilter(QObject):
    """Intercepts Ctrl+wheel and trackpad pinch-zoom over a chat WebEngineView container."""

    def __init__(
        self,
        window: QWindow,
        state: ChatWindowViewState,
        *,
        target_object_name: str = "chatViewContainer",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._state = state
        self._target_object_name = target_object_name
        self._clock = clock
        self._wheel_accum: int = 0
        self._last_wheel_ts: float = 0.0

    def _is_over_target(self, position: QPointF) -> bool:
        target = self._window.findChild(QQuickItem, self._target_object_name)
        if target is None:
            return True
        return bool(target.contains(target.mapFromScene(position)))

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Wheel:
            mods = event.modifiers()
            is_ctrl_wheel = bool(
                mods & Qt.KeyboardModifier.ControlModifier
            ) and not bool(mods & Qt.KeyboardModifier.AltModifier)
            if not is_ctrl_wheel:
                self._wheel_accum = 0
                return False
            if not self._is_over_target(event.position()):
                return False

            dy = int(event.angleDelta().y())
            if dy == 0:
                py = int(event.pixelDelta().y())
                if py != 0:
                    dy = py * 2
            if dy == 0:
                return False

            now = self._clock()
            if (
                (now - self._last_wheel_ts) > WHEEL_RESET_GAP_S
                or (self._wheel_accum > 0 and dy < 0)
                or (self._wheel_accum < 0 and dy > 0)
            ):
                self._wheel_accum = 0
            self._last_wheel_ts = now
            self._wheel_accum += dy

            while self._wheel_accum >= WHEEL_STEP_DELTA:
                zoom_in(self._state)
                self._wheel_accum -= WHEEL_STEP_DELTA
            while self._wheel_accum <= -WHEEL_STEP_DELTA:
                zoom_out(self._state)
                self._wheel_accum += WHEEL_STEP_DELTA

            event.accept()
            return True

        if etype == QEvent.Type.NativeGesture:
            if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                if not self._is_over_target(event.position()):
                    return False
                delta = float(event.value())
                if delta != 0.0:
                    set_zoom_factor(self._state, self._state.zoomFactor * (1.0 + delta))
                event.accept()
                return True

        return False


class ChatWindowController(QObject):
    """Thin QML controller exposed to TerminalWindow.qml and ChatWindow.qml."""

    def __init__(
        self,
        state: ChatWindowViewState,
        *,
        settings: QSettings | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._settings = settings
        self._zoom_filters: list[ChatWindowZoomFilter] = []
        self._geometry_controller: ChatWindowGeometryController | None = None
        self._geometry_restored = False
        if self._settings is not None:
            self._state.zoomFactorChanged.connect(self._persist_zoom_factor)

    def _persist_zoom_factor(self, factor: float) -> None:
        if self._settings is not None:
            save_zoom_factor(self._settings, factor)

    def attach_window_geometry(self, window: QWindow) -> ChatWindowGeometryController:
        self._geometry_controller = ChatWindowGeometryController(
            window, self._settings, parent=self
        )
        self._geometry_restored = False
        return self._geometry_controller

    def save_window_geometry_now(self, *, sync: bool = True) -> None:
        if self._geometry_controller is not None and self._geometry_restored:
            self._geometry_controller.save_now(sync=sync)

    def install_zoom_filter(
        self,
        window: QWindow,
        *,
        target_object_name: str = "chatViewContainer",
    ) -> ChatWindowZoomFilter:
        flt = ChatWindowZoomFilter(
            window, self._state, target_object_name=target_object_name
        )
        window.installEventFilter(flt)
        self._zoom_filters.append(flt)
        return flt

    @Slot(str)
    def updateTitle(self, title: str) -> None:
        update_window_title(self._state, title)

    @Slot()
    def toggleDevTools(self) -> None:
        toggle_dev_tools(self._state)

    @Slot()
    def popOutChat(self) -> None:
        set_chat_popped_out(self._state, True, raise_window=True)

    @Slot()
    def dockChat(self) -> None:
        self.save_window_geometry_now(sync=True)
        set_chat_popped_out(self._state, False, raise_window=False)

    @Slot()
    def saveWindowGeometryNow(self) -> None:
        self.save_window_geometry_now(sync=True)

    @Slot(result=bool)
    def showOrRaiseChatWindow(self) -> bool:
        """Restore saved geometry on first pop-out, or raise preserving maximized/fullscreen."""
        if self._geometry_controller is None:
            return False
        if not self._geometry_restored:
            self._geometry_restored = True
            self._geometry_controller.restore_and_show()
        else:
            self._geometry_controller.raise_window()
        return True

    @Slot()
    def zoomIn(self) -> None:
        zoom_in(self._state)

    @Slot()
    def zoomOut(self) -> None:
        zoom_out(self._state)

    @Slot()
    def resetZoom(self) -> None:
        reset_zoom(self._state)

    @Slot(float)
    def setZoomFactor(self, factor: float) -> None:
        set_zoom_factor(self._state, factor)

    @Slot(str, result=bool)
    def openInSystemBrowser(self, url: str) -> bool:
        if not url:
            return False
        parsed = urlparse(url)
        if (parsed.scheme or "").lower() not in (
            "http",
            "https",
            "mailto",
            "t3code",
        ):
            log.warning(
                "Refusing to open external URL with unsupported scheme: %s",
                parsed.scheme,
            )
            return False
        log.info("Opening external URL: %s", url)
        return bool(QDesktopServices.openUrl(QUrl(url)))

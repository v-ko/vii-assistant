"""Purely visual browser & desktop surface drivers (screenshots + synthetic input only).

Strict contract: NO DOM parsing, NO HTML reading, NO JavaScript evaluation.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QEvent,
    QIODevice,
    QPoint,
    QPointF,
    Qt,
    QUrl,
)
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from assistant.visual.models import CapturedFrame
from assistant.visual.scroll import frame_pixel_diff

log = logging.getLogger(__name__)

DEFAULT_BROWSER_PROFILE_DIR = (
    Path.home() / ".local" / "share" / "vii-assistant" / "visual_browser_profile"
)


@runtime_checkable
class VisualSurface(Protocol):
    """Abstract visual-only surface interface."""

    async def open_url(self, url: str) -> None: ...
    async def capture(self) -> CapturedFrame: ...
    async def click(self, x: int, y: int, button: str = "left") -> None: ...
    async def move(self, x: int, y: int) -> None: ...
    async def probe_link_at(self, x: int, y: int) -> str: ...
    async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None: ...
    async def type_text(self, text: str) -> None: ...
    async def press_key(self, key: str, modifiers: list[str] | None = None) -> None: ...
    async def wait_visual_settle(
        self,
        *,
        min_wait_s: float = 0.35,
        max_wait_s: float = 4.0,
        diff_threshold: float = 0.002,
    ) -> CapturedFrame: ...
    async def close(self) -> None: ...


def _ensure_qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        # In offscreen headless mode, Chromium cannot allocate hardware Skia/Vulkan
        # surfaces; force clean software compositing before QApplication boots.
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
            if "--disable-gpu" not in flags:
                os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
                    f"{flags} --disable-gpu --disable-gpu-compositing".strip()
                )
        app = QApplication(["vii-visual"])
    assert isinstance(app, QApplication)
    return app


def _pump_qt(duration_s: float = 0.05, step_s: float = 0.015) -> None:
    app = _ensure_qt_app()
    deadline = time.monotonic() + duration_s
    while True:
        app.processEvents()
        if time.monotonic() >= deadline:
            break
        time.sleep(min(step_s, max(0.001, deadline - time.monotonic())))


class QtWebEngineVisualDriver:
    """Visual-only browser driver backed by ``PySide6.QtWebEngineWidgets``.

    - Keeps ordinary QtWebEngine identity (no UA rewriting).
    - Persists cookies/storage in a dedicated profile directory so the user can
      log in once in visible mode and keep their session.
    - Captures viewport purely via ``QWebEngineView.grab()`` with explicit raw,
      logical, and DPR dimensions.
    - Sends synthetic Qt mouse/wheel/key events directly to the Chromium render
      widget on the GUI thread (zero JS injection, zero DOM access).
    """

    def __init__(
        self,
        *,
        viewport: tuple[int, int] = (1280, 860),
        visible: bool = False,
        profile_dir: str | Path | None = None,
        window_title: str = "Vii Visual Assistant Browser",
    ) -> None:
        from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
        from PySide6.QtWebEngineWidgets import QWebEngineView

        self._app = _ensure_qt_app()
        self._viewport = viewport
        self._visible = visible
        self._profile_dir = Path(profile_dir or DEFAULT_BROWSER_PROFILE_DIR)
        self._profile_dir.mkdir(parents=True, exist_ok=True)

        self._profile = QWebEngineProfile("vii_visual")
        self._profile.setPersistentStoragePath(str(self._profile_dir / "storage"))
        self._profile.setCachePath(str(self._profile_dir / "cache"))
        self._profile.setPersistentCookiesPolicy(
            QWebEngineProfile.PersistentCookiesPolicy.ForcePersistentCookies
        )

        self._page = QWebEnginePage(self._profile)
        self._view = QWebEngineView()
        self._view.setPage(self._page)
        self._view.setWindowTitle(window_title)
        self._view.resize(viewport[0], viewport[1])

        self._load_finished = False
        self._last_hovered_url: str = ""
        self._page.loadFinished.connect(self._on_load_finished)
        self._page.linkHovered.connect(self._on_link_hovered)
        self._pump_task: asyncio.Task[None] | None = None

        if visible:
            self._view.show()
            self._view.raise_()
            self._view.activateWindow()
        else:
            # Show offscreen so Chromium actually composites frames for grab()
            self._view.show()

        _pump_qt(0.15)

    def start_event_pump(self, interval_s: float = 0.02) -> None:
        """Keep the Qt GUI window responsive while asyncio awaits network/human input."""
        if self._pump_task is not None and not self._pump_task.done():
            return

        async def _loop() -> None:
            try:
                while self._view is not None:
                    self._app.processEvents()
                    await asyncio.sleep(interval_s)
            except asyncio.CancelledError:
                pass

        self._pump_task = asyncio.create_task(_loop())

    async def stop_event_pump(self) -> None:
        if self._pump_task is not None:
            self._pump_task.cancel()
            try:
                await self._pump_task
            except asyncio.CancelledError:
                pass
            self._pump_task = None

    def _on_load_finished(self, ok: bool) -> None:
        self._load_finished = True
        log.debug("QtWebEngine loadFinished ok=%s", ok)

    def _on_link_hovered(self, url: str) -> None:
        self._last_hovered_url = str(url or "").strip()

    def _resolve_input_target(self) -> QWidget:
        """Locate the actual Chromium RenderWidgetHostViewQt child widget."""
        fp = self._view.focusProxy()
        if fp is not None:
            return fp
        for child in self._view.findChildren(QWidget):
            cls = child.metaObject().className()
            if "RenderWidgetHostView" in cls or "OpenGL" in cls:
                return child
        return self._view

    async def _pump_async(self, duration_s: float = 0.05) -> None:
        deadline = time.monotonic() + duration_s
        while True:
            self._app.processEvents()
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            await asyncio.sleep(min(0.02, rem))

    async def open_url(self, url: str, *, wait_load_s: float = 12.0) -> None:
        self._load_finished = False
        self._view.setUrl(QUrl(url))
        deadline = time.monotonic() + wait_load_s
        while not self._load_finished and time.monotonic() < deadline:
            await self._pump_async(0.05)
        await self._pump_async(0.35)

    async def capture(self) -> CapturedFrame:
        self._app.processEvents()
        pixmap = self._view.grab()
        logical_w = max(1, int(self._view.width()))
        logical_h = max(1, int(self._view.height()))
        img = pixmap.toImage()
        raw_w = max(1, int(img.width()))
        raw_h = max(1, int(img.height()))
        dpr = (
            float(pixmap.devicePixelRatio())
            if pixmap.devicePixelRatio() > 0
            else (raw_w / float(logical_w))
        )

        ba = QByteArray()
        qbuf = QBuffer(ba)
        qbuf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(qbuf, "PNG")
        qbuf.close()
        png_bytes = bytes(ba.data())

        return CapturedFrame(
            png_bytes=png_bytes,
            raw_width=raw_w,
            raw_height=raw_h,
            logical_width=logical_w,
            logical_height=logical_h,
            dpr=round(dpr, 4),
            timestamp=time.monotonic(),
        )

    def _map_global(self, target: QWidget, local_pt: QPointF) -> QPointF:
        gp = target.mapToGlobal(local_pt.toPoint())
        return QPointF(float(gp.x()), float(gp.y()))

    async def move(self, x: int, y: int) -> None:
        target = self._resolve_input_target()
        local_pt = QPointF(float(x), float(y))
        global_pt = self._map_global(target, local_pt)
        ev = QMouseEvent(
            QEvent.Type.MouseMove,
            local_pt,
            global_pt,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(target, ev)
        await self._pump_async(0.03)

    async def probe_link_at(self, x: int, y: int) -> str:
        """Hover pointer at logical (x, y) and read browser's native link-hover URL.

        Uses Chromium/QtWebEngine's built-in accessibility/status-bar ``linkHovered``
        signal — zero JS evaluation, zero DOM inspection.
        Resets the pointer briefly to a neutral corner first so Chromium always
        emits a fresh ``linkHovered`` transition even when re-probing a link that
        was already under the cursor.
        """
        reset_x = 2 if (x > 24 or y > 24) else max(2, self._logical_width - 2)
        await self.move(reset_x, 2)
        self._last_hovered_url = ""
        await self.move(x, y)
        deadline = time.monotonic() + 0.14
        while not self._last_hovered_url and time.monotonic() < deadline:
            await self._pump_async(0.025)
        return self._last_hovered_url

    async def click(self, x: int, y: int, button: str = "left") -> None:
        target = self._resolve_input_target()
        target.setFocus(Qt.FocusReason.MouseFocusReason)
        btn = {
            "left": Qt.MouseButton.LeftButton,
            "right": Qt.MouseButton.RightButton,
            "middle": Qt.MouseButton.MiddleButton,
        }.get(button, Qt.MouseButton.LeftButton)

        local_pt = QPointF(float(x), float(y))
        global_pt = self._map_global(target, local_pt)

        await self.move(x, y)
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            local_pt,
            global_pt,
            btn,
            btn,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            local_pt,
            global_pt,
            btn,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(target, press)
        await self._pump_async(0.04)
        QApplication.sendEvent(target, release)
        await self._pump_async(0.08)

    async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None:
        """Send segmented synthetic QWheelEvents (negative delta_y scrolls down)."""
        if delta_y == 0:
            return
        target = self._resolve_input_target()
        target.setFocus(Qt.FocusReason.MouseFocusReason)
        await self.move(x, y)

        steps = max(1, int(steps))
        per_step = int(round(delta_y / steps))
        remainder = delta_y - per_step * steps
        local_pt = QPointF(float(x), float(y))
        global_pt = self._map_global(target, local_pt)

        for i in range(steps):
            dy = per_step + (remainder if i == steps - 1 else 0)
            if dy == 0:
                continue
            # Standard mouse wheel notch = 120 eighths of a degree; pixelDelta
            # provides smooth pixel-accurate scrolling in Chromium.
            wheel_ev = QWheelEvent(
                local_pt,
                global_pt,
                QPoint(0, dy),
                QPoint(0, dy),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(target, wheel_ev)
            await self._pump_async(0.06)

    async def type_text(self, text: str) -> None:
        target = self._resolve_input_target()
        target.setFocus(Qt.FocusReason.OtherFocusReason)
        for ch in text:
            press = QKeyEvent(
                QEvent.Type.KeyPress,
                0,
                Qt.KeyboardModifier.NoModifier,
                ch,
            )
            release = QKeyEvent(
                QEvent.Type.KeyRelease,
                0,
                Qt.KeyboardModifier.NoModifier,
                ch,
            )
            QApplication.sendEvent(target, press)
            QApplication.sendEvent(target, release)
            await self._pump_async(0.025)

    async def press_key(self, key: str, modifiers: list[str] | None = None) -> None:
        target = self._resolve_input_target()
        target.setFocus(Qt.FocusReason.OtherFocusReason)
        key_map = {
            "Enter": Qt.Key.Key_Return,
            "Return": Qt.Key.Key_Return,
            "Escape": Qt.Key.Key_Escape,
            "Tab": Qt.Key.Key_Tab,
            "Backspace": Qt.Key.Key_Backspace,
            "PageDown": Qt.Key.Key_PageDown,
            "PageUp": Qt.Key.Key_PageUp,
            "ArrowDown": Qt.Key.Key_Down,
            "ArrowUp": Qt.Key.Key_Up,
            "Space": Qt.Key.Key_Space,
        }
        qt_key = key_map.get(key, Qt.Key.Key_unknown)
        qt_mod = Qt.KeyboardModifier.NoModifier
        for m in modifiers or []:
            if m.lower() in ("ctrl", "control"):
                qt_mod |= Qt.KeyboardModifier.ControlModifier
            elif m.lower() == "shift":
                qt_mod |= Qt.KeyboardModifier.ShiftModifier
            elif m.lower() == "alt":
                qt_mod |= Qt.KeyboardModifier.AltModifier

        press = QKeyEvent(QEvent.Type.KeyPress, qt_key, qt_mod)
        release = QKeyEvent(QEvent.Type.KeyRelease, qt_key, qt_mod)
        QApplication.sendEvent(target, press)
        await self._pump_async(0.03)
        QApplication.sendEvent(target, release)
        await self._pump_async(0.05)

    async def wait_visual_settle(
        self,
        *,
        min_wait_s: float = 0.35,
        max_wait_s: float = 4.0,
        diff_threshold: float = 0.002,
    ) -> CapturedFrame:
        await self._pump_async(min_wait_s)
        prev = await self.capture()
        deadline = time.monotonic() + max(0.1, max_wait_s - min_wait_s)
        while time.monotonic() < deadline:
            await self._pump_async(0.18)
            cur = await self.capture()
            if frame_pixel_diff(prev, cur) <= diff_threshold:
                return cur
            prev = cur
        return prev

    async def close(self) -> None:
        await self.stop_event_pump()
        if self._view is not None:
            self._view.close()
            self._view.setPage(None)
        if self._page is not None:
            self._page.deleteLater()
            self._page = None
        if self._view is not None:
            self._view.deleteLater()
            self._view = None
        # Flush deferred deletes before releasing QWebEngineProfile
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        await self._pump_async(0.08)
        self._profile = None


class DesktopWindowDriver:
    """Secondary VisualSurface adapter delegating to desktop capture + input_control.

    Allows driving an arbitrary external browser window (e.g. Firefox) through
    the same visual-only workflow engine.
    """

    def __init__(
        self, *, screen_name: str = "", window_offset: tuple[int, int] = (0, 0)
    ) -> None:
        self._screen_name = screen_name
        self._offset_x, self._offset_y = window_offset

    async def open_url(self, url: str) -> None:
        log.info(
            "DesktopWindowDriver.open_url(%r): user/OS manages URL navigation", url
        )

    async def capture(self) -> CapturedFrame:
        from assistant.services.screen_share import default_capture_screen

        cap = await default_capture_screen(self._screen_name, max_width=1920)
        return CapturedFrame(
            png_bytes=cap.data,
            raw_width=cap.width,
            raw_height=cap.height,
            logical_width=cap.width,
            logical_height=cap.height,
            dpr=1.0,
            timestamp=time.monotonic(),
        )

    async def move(self, x: int, y: int) -> None:
        from assistant.services import input_control

        await input_control.move_pointer(self._offset_x + x, self._offset_y + y)

    async def probe_link_at(self, x: int, y: int) -> str:
        await self.move(x, y)
        return ""

    async def click(self, x: int, y: int, button: str = "left") -> None:
        from assistant.services import input_control

        btn = {"left": 0, "right": 1, "middle": 2}.get(button, 0)
        await input_control.click(self._offset_x + x, self._offset_y + y, button=btn)

    async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None:
        from assistant.services import input_control

        await self.move(x, y)
        notches = max(1, abs(delta_y) // 100)
        signed = notches if delta_y > 0 else -notches
        await input_control.scroll(signed)

    async def type_text(self, text: str) -> None:
        from assistant.services import input_control

        await input_control.type_text(text)

    async def press_key(self, key: str, modifiers: list[str] | None = None) -> None:
        from assistant.services import input_control

        await input_control.type_text("\n" if key in ("Enter", "Return") else "")

    async def wait_visual_settle(
        self,
        *,
        min_wait_s: float = 0.35,
        max_wait_s: float = 4.0,
        diff_threshold: float = 0.002,
    ) -> CapturedFrame:
        await asyncio.sleep(min_wait_s)
        prev = await self.capture()
        deadline = time.monotonic() + max(0.1, max_wait_s - min_wait_s)
        while time.monotonic() < deadline:
            await asyncio.sleep(0.2)
            cur = await self.capture()
            if frame_pixel_diff(prev, cur) <= diff_threshold:
                return cur
            prev = cur
        return prev

    async def close(self) -> None:
        return None

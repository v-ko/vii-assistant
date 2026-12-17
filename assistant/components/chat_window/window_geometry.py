"""Window geometry persistence and state-preserving raise for the standalone Chat window.

Handles:
- Loading, clamping, and restoring normal window geometry (x, y, width, height)
  and window state (windowed, maximized, fullscreen) via QSettings.
- Debounced tracking of windowed geometry so pre-maximize WM resize events never
  overwrite the user's saved normal (unmaximized) geometry.
- Raising/activating the window on thread switches without de-maximizing or
  losing fullscreen state (avoiding QWindow.show()'s implicit showNormal()).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from PySide6.QtCore import QEvent, QObject, QRect, QSettings, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QWindow
from shiboken6 import isValid as _qt_is_valid

WindowStateName = Literal["windowed", "maximized", "fullscreen"]

DEFAULT_WINDOW_WIDTH = 680
DEFAULT_WINDOW_HEIGHT = 820
MIN_WINDOW_WIDTH = 380
MIN_WINDOW_HEIGHT = 420

WINDOW_STATE_WINDOWED: WindowStateName = "windowed"
WINDOW_STATE_MAXIMIZED: WindowStateName = "maximized"
WINDOW_STATE_FULLSCREEN: WindowStateName = "fullscreen"
_VALID_WINDOW_STATES: frozenset[str] = frozenset(
    {WINDOW_STATE_WINDOWED, WINDOW_STATE_MAXIMIZED, WINDOW_STATE_FULLSCREEN}
)

WINDOW_X_KEY = "chatWindow/x"
WINDOW_Y_KEY = "chatWindow/y"
WINDOW_WIDTH_KEY = "chatWindow/width"
WINDOW_HEIGHT_KEY = "chatWindow/height"
WINDOW_STATE_KEY = "chatWindow/windowState"

DEFAULT_SAVE_DEBOUNCE_MS = 200
_MIN_VISIBLE_WIDTH = 100
_MIN_VISIBLE_HEIGHT = 50


@dataclass(frozen=True)
class WindowGeometryState:
    """Persisted normal geometry and active display state of the Chat window."""

    width: int = DEFAULT_WINDOW_WIDTH
    height: int = DEFAULT_WINDOW_HEIGHT
    x: int | None = None
    y: int | None = None
    window_state: WindowStateName = WINDOW_STATE_WINDOWED


def _parse_int(raw: object) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return int(round(raw))
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            try:
                num = float(text)
            except ValueError:
                return None
            return int(round(num)) if math.isfinite(num) else None
    return None


def _parse_window_state(raw: object) -> WindowStateName:
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in _VALID_WINDOW_STATES:
            return normalized  # type: ignore[return-value]
    return WINDOW_STATE_WINDOWED


def load_saved_window_geometry(settings: QSettings) -> WindowGeometryState:
    """Read and validate persisted Chat window geometry and state from QSettings."""
    raw_width = _parse_int(settings.value(WINDOW_WIDTH_KEY))
    raw_height = _parse_int(settings.value(WINDOW_HEIGHT_KEY))
    width = (
        max(MIN_WINDOW_WIDTH, raw_width)
        if raw_width and raw_width > 0
        else DEFAULT_WINDOW_WIDTH
    )
    height = (
        max(MIN_WINDOW_HEIGHT, raw_height)
        if raw_height and raw_height > 0
        else DEFAULT_WINDOW_HEIGHT
    )

    raw_x = _parse_int(settings.value(WINDOW_X_KEY))
    raw_y = _parse_int(settings.value(WINDOW_Y_KEY))
    if raw_x is not None and raw_y is not None:
        x: int | None = raw_x
        y: int | None = raw_y
    else:
        x = None
        y = None

    window_state = _parse_window_state(settings.value(WINDOW_STATE_KEY))
    return WindowGeometryState(
        width=width,
        height=height,
        x=x,
        y=y,
        window_state=window_state,
    )


def save_window_geometry(
    settings: QSettings,
    geometry: WindowGeometryState,
    *,
    sync: bool = False,
) -> None:
    """Persist Chat window normal geometry and active state into QSettings."""
    settings.setValue(WINDOW_WIDTH_KEY, max(MIN_WINDOW_WIDTH, int(geometry.width)))
    settings.setValue(WINDOW_HEIGHT_KEY, max(MIN_WINDOW_HEIGHT, int(geometry.height)))
    if geometry.x is not None and geometry.y is not None:
        settings.setValue(WINDOW_X_KEY, int(geometry.x))
        settings.setValue(WINDOW_Y_KEY, int(geometry.y))
    settings.setValue(WINDOW_STATE_KEY, _parse_window_state(geometry.window_state))
    if sync:
        settings.sync()


def clamp_geometry_to_screens(
    geometry: WindowGeometryState,
    screen_geometries: Sequence[QRect],
    *,
    primary_screen: QRect | None = None,
    min_width: int = MIN_WINDOW_WIDTH,
    min_height: int = MIN_WINDOW_HEIGHT,
) -> WindowGeometryState:
    """Keep restored normal geometry visible on at least one connected screen."""
    width = max(min_width, int(geometry.width))
    height = max(min_height, int(geometry.height))
    x = geometry.x
    y = geometry.y

    valid_screens = [
        r for r in screen_geometries if r.isValid() and r.width() > 0 and r.height() > 0
    ]
    if not valid_screens:
        return WindowGeometryState(
            width=width,
            height=height,
            x=x,
            y=y,
            window_state=geometry.window_state,
        )

    fallback = (
        primary_screen
        if primary_screen is not None
        and primary_screen.isValid()
        and primary_screen.width() > 0
        and primary_screen.height() > 0
        else valid_screens[0]
    )

    if x is None or y is None:
        clamped_w = min(width, fallback.width())
        clamped_h = min(height, fallback.height())
        return WindowGeometryState(
            width=clamped_w,
            height=clamped_h,
            x=None,
            y=None,
            window_state=geometry.window_state,
        )

    rect = QRect(x, y, width, height)
    best_screen: QRect | None = None
    best_intersection: QRect | None = None
    best_area = 0
    for screen in valid_screens:
        inter = rect.intersected(screen)
        if not inter.isEmpty():
            area = inter.width() * inter.height()
            if area > best_area:
                best_area = area
                best_screen = screen
                best_intersection = inter

    min_vis_w = min(_MIN_VISIBLE_WIDTH, width)
    min_vis_h = min(_MIN_VISIBLE_HEIGHT, height)
    has_meaningful_overlap = (
        best_screen is not None
        and best_intersection is not None
        and best_intersection.width() >= min_vis_w
        and best_intersection.height() >= min_vis_h
    )

    if not has_meaningful_overlap or best_screen is None:
        target = fallback
        clamped_w = min(width, target.width())
        clamped_h = min(height, target.height())
        centered_x = target.left() + max(0, (target.width() - clamped_w) // 2)
        centered_y = target.top() + max(0, (target.height() - clamped_h) // 2)
        return WindowGeometryState(
            width=clamped_w,
            height=clamped_h,
            x=centered_x,
            y=centered_y,
            window_state=geometry.window_state,
        )

    target = best_screen
    clamped_w = min(width, target.width())
    clamped_h = min(height, target.height())
    resized = clamped_w != width or clamped_h != height

    clamped_x = x
    clamped_y = y
    if resized:
        max_x = max(target.left(), target.right() - clamped_w + 1)
        max_y = max(target.top(), target.bottom() - clamped_h + 1)
        clamped_x = min(max(clamped_x, target.left()), max_x)
        clamped_y = min(max(clamped_y, target.top()), max_y)
    else:
        # Keep the titlebar below the top edge and enough of the window on-screen to grab
        if clamped_y < target.top():
            clamped_y = target.top()
        max_y = target.bottom() - min(_MIN_VISIBLE_HEIGHT, clamped_h) + 1
        if clamped_y > max_y:
            clamped_y = max(target.top(), target.bottom() - clamped_h + 1)
        min_x = target.left() - clamped_w + min(_MIN_VISIBLE_WIDTH, clamped_w)
        max_x = target.right() - min(_MIN_VISIBLE_WIDTH, clamped_w) + 1
        if clamped_x < min_x:
            clamped_x = target.left()
        elif clamped_x > max_x:
            clamped_x = max(target.left(), target.right() - clamped_w + 1)

    return WindowGeometryState(
        width=clamped_w,
        height=clamped_h,
        x=clamped_x,
        y=clamped_y,
        window_state=geometry.window_state,
    )


def _platform_supports_global_position() -> bool:
    platform = (QGuiApplication.platformName() or "").lower()
    return not platform.startswith("wayland")


def _active_state_from_visibility(
    visibility: QWindow.Visibility,
) -> WindowStateName | None:
    if visibility == QWindow.Visibility.Maximized:
        return WINDOW_STATE_MAXIMIZED
    if visibility == QWindow.Visibility.FullScreen:
        return WINDOW_STATE_FULLSCREEN
    if visibility == QWindow.Visibility.Windowed:
        return WINDOW_STATE_WINDOWED
    return None


class ChatWindowGeometryController(QObject):
    """Restores, tracks, persists, and raises a QWindow while preserving its geometry/state."""

    def __init__(
        self,
        window: QWindow,
        settings: QSettings | None = None,
        *,
        debounce_ms: int = DEFAULT_SAVE_DEBOUNCE_MS,
        supports_global_position: bool | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._window = window
        self._settings = settings
        self._supports_global_position = (
            _platform_supports_global_position()
            if supports_global_position is None
            else bool(supports_global_position)
        )
        self._normal_geometry = WindowGeometryState()
        self._last_active_state: WindowStateName = WINDOW_STATE_WINDOWED
        self._attached = False

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(max(0, int(debounce_ms)))
        self._save_timer.timeout.connect(self._on_save_timer)

    @property
    def normal_geometry(self) -> WindowGeometryState:
        return self._normal_geometry

    @property
    def last_active_state(self) -> WindowStateName:
        return self._last_active_state

    def _window_alive(self) -> bool:
        return _qt_is_valid(self._window)

    def _is_window_normal_visible(self) -> bool:
        if not self._window_alive():
            return False
        if not self._window.isVisible():
            return False
        if self._window.visibility() != QWindow.Visibility.Windowed:
            return False
        states = self._window.windowStates()
        non_normal = (
            Qt.WindowState.WindowMaximized
            | Qt.WindowState.WindowFullScreen
            | Qt.WindowState.WindowMinimized
        )
        return not bool(states & non_normal)

    def _capture_normal_geometry(self) -> None:
        if not self._is_window_normal_visible():
            return
        width = self._window.width()
        height = self._window.height()
        if width <= 0 or height <= 0:
            return
        if self._supports_global_position:
            x: int | None = self._window.x()
            y: int | None = self._window.y()
        else:
            x = self._normal_geometry.x
            y = self._normal_geometry.y
        self._normal_geometry = WindowGeometryState(
            width=max(MIN_WINDOW_WIDTH, width),
            height=max(MIN_WINDOW_HEIGHT, height),
            x=x,
            y=y,
            window_state=self._last_active_state,
        )

    def _current_persisted_state(self) -> WindowGeometryState:
        return WindowGeometryState(
            width=self._normal_geometry.width,
            height=self._normal_geometry.height,
            x=self._normal_geometry.x,
            y=self._normal_geometry.y,
            window_state=self._last_active_state,
        )

    def _persist(self, *, sync: bool = False) -> None:
        if self._settings is None:
            return
        save_window_geometry(self._settings, self._current_persisted_state(), sync=sync)

    def _connect_window_signals(self) -> None:
        if self._attached or not self._window_alive():
            return
        self._attached = True
        self._window.xChanged.connect(self._on_geometry_changed)
        self._window.yChanged.connect(self._on_geometry_changed)
        self._window.widthChanged.connect(self._on_geometry_changed)
        self._window.heightChanged.connect(self._on_geometry_changed)
        self._window.visibilityChanged.connect(self._on_visibility_changed)
        self._window.installEventFilter(self)

    def restore_and_show(
        self,
        *,
        screen_geometries: Sequence[QRect] | None = None,
        primary_screen: QRect | None = None,
    ) -> WindowGeometryState:
        """Apply saved geometry/state before mapping the window, wire tracking, and show it."""
        loaded = (
            load_saved_window_geometry(self._settings)
            if self._settings is not None
            else WindowGeometryState()
        )
        if not self._supports_global_position:
            # Keep loaded x/y untouched in QSettings, but don't apply global position on Wayland
            apply_source = WindowGeometryState(
                width=loaded.width,
                height=loaded.height,
                x=None,
                y=None,
                window_state=loaded.window_state,
            )
        else:
            apply_source = loaded

        if screen_geometries is None:
            screens = [s.availableGeometry() for s in QGuiApplication.screens()]
            primary = QGuiApplication.primaryScreen()
            resolved_primary = (
                primary.availableGeometry() if primary is not None else None
            )
        else:
            screens = list(screen_geometries)
            resolved_primary = primary_screen

        min_w = max(self._window.minimumWidth(), MIN_WINDOW_WIDTH)
        min_h = max(self._window.minimumHeight(), MIN_WINDOW_HEIGHT)
        clamped = clamp_geometry_to_screens(
            apply_source,
            screens,
            primary_screen=resolved_primary,
            min_width=min_w,
            min_height=min_h,
        )

        # Preserve any previously saved x/y on Wayland so we never clobber cross-session coords
        self._normal_geometry = WindowGeometryState(
            width=clamped.width,
            height=clamped.height,
            x=clamped.x if self._supports_global_position else loaded.x,
            y=clamped.y if self._supports_global_position else loaded.y,
            window_state=clamped.window_state,
        )
        self._last_active_state = clamped.window_state

        self._window.resize(clamped.width, clamped.height)
        if (
            self._supports_global_position
            and clamped.x is not None
            and clamped.y is not None
        ):
            self._window.setPosition(clamped.x, clamped.y)

        # Create the native platform window with the restored normal geometry before showing
        # maximized/fullscreen so unmaximizing restores to the saved normal geometry.
        self._window.create()
        self._connect_window_signals()

        if clamped.window_state == WINDOW_STATE_MAXIMIZED:
            self._window.showMaximized()
        elif clamped.window_state == WINDOW_STATE_FULLSCREEN:
            self._window.showFullScreen()
        else:
            self._window.showNormal()

        return clamped

    def raise_window(self) -> None:
        """Bring the window to front without altering Maximized/FullScreen/Windowed geometry."""
        if not self._window_alive():
            return
        vis = self._window.visibility()
        if (
            vis in (QWindow.Visibility.Minimized, QWindow.Visibility.Hidden)
            or not self._window.isVisible()
        ):
            states = self._window.windowStates()
            if states & Qt.WindowState.WindowFullScreen:
                target_state: WindowStateName = WINDOW_STATE_FULLSCREEN
            elif states & Qt.WindowState.WindowMaximized:
                target_state = WINDOW_STATE_MAXIMIZED
            else:
                target_state = self._last_active_state

            if target_state == WINDOW_STATE_FULLSCREEN:
                self._window.showFullScreen()
            elif target_state == WINDOW_STATE_MAXIMIZED:
                self._window.showMaximized()
            else:
                self._window.showNormal()

        self._window.raise_()
        self._window.requestActivate()

    def save_now(self, *, sync: bool = False) -> None:
        """Flush current normal geometry and last active state to QSettings."""
        self._save_timer.stop()
        if self._window_alive():
            active_state = _active_state_from_visibility(self._window.visibility())
            if active_state is not None and self._window.isVisible():
                self._last_active_state = active_state
            self._capture_normal_geometry()
        self._persist(sync=sync)

    def _on_geometry_changed(self, _value: int = 0) -> None:
        if self._is_window_normal_visible():
            self._save_timer.start()

    def _on_save_timer(self) -> None:
        if not self._is_window_normal_visible():
            return
        self._capture_normal_geometry()
        self._persist(sync=False)

    def _on_visibility_changed(self, visibility: QWindow.Visibility) -> None:
        active_state = _active_state_from_visibility(visibility)
        if active_state is None:
            # Minimized or Hidden: cancel any pending resize save and keep last active state
            self._save_timer.stop()
            return

        self._last_active_state = active_state
        if active_state in (WINDOW_STATE_MAXIMIZED, WINDOW_STATE_FULLSCREEN):
            # Cancel pending windowed geometry save so pre-maximize resize events don't clobber it
            self._save_timer.stop()
            self._persist(sync=False)
        else:
            self._persist(sync=False)
            self._save_timer.start()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._window and event.type() == QEvent.Type.Close:
            self.save_now(sync=True)
        return False

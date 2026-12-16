"""Cross-platform user notifications via QSystemTrayIcon."""

from __future__ import annotations

import logging
from typing import Literal

from PySide6.QtCore import QCoreApplication, QThread, QTimer
from PySide6.QtWidgets import QSystemTrayIcon

log = logging.getLogger(__name__)

NotificationLevel = Literal["info", "warning", "error"]

_ICON_BY_LEVEL: dict[NotificationLevel, QSystemTrayIcon.MessageIcon] = {
    "info": QSystemTrayIcon.MessageIcon.Information,
    "warning": QSystemTrayIcon.MessageIcon.Warning,
    "error": QSystemTrayIcon.MessageIcon.Critical,
}


def _show_on_tray(
    tray: QSystemTrayIcon,
    title: str,
    message: str,
    level: NotificationLevel,
    timeout_ms: int,
) -> None:
    icon = _ICON_BY_LEVEL.get(level, QSystemTrayIcon.MessageIcon.Information)
    tray.showMessage(title, message, icon, timeout_ms)


def notify_user(
    title: str,
    message: str,
    *,
    level: NotificationLevel = "info",
    timeout_ms: int = 5000,
) -> bool:
    """Display a desktop notification using the app's QSystemTrayIcon.

    Safe to call from any thread or in headless/test runs where no tray icon
    exists (falls back to logging and returns False).
    """
    text = message.strip()
    if level == "error":
        log.error("%s: %s", title, text)
    elif level == "warning":
        log.warning("%s: %s", title, text)
    else:
        log.info("%s: %s", title, text)

    from assistant.facade import vii

    app = getattr(vii, "_app", None)
    tray = getattr(app, "tray_icon", None)
    if tray is None or not isinstance(tray, QSystemTrayIcon):
        return False
    if not tray.isVisible() or not QSystemTrayIcon.supportsMessages():
        return False

    qapp = QCoreApplication.instance()
    if qapp is not None and QThread.currentThread() is not qapp.thread():
        QTimer.singleShot(
            0, tray, lambda: _show_on_tray(tray, title, text, level, timeout_ms)
        )
    else:
        _show_on_tray(tray, title, text, level, timeout_ms)
    return True

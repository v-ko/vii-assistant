"""Central logging configuration.

Call :func:`configure_logging` once from each process entry point
(GUI app, headless experiment runner, inference server). Keeping this
explicit avoids surprising import-time side effects.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

_LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
_LOG_MAX_BYTES = 5 * 1024 * 1024
_LOG_BACKUP_COUNT = 3
_QT_HANDLER_INSTALLED = False
_EXCEPTHOOKS_INSTALLED = False


def _resolve_level(level: int | None) -> int:
    if level is not None:
        return level
    env_name = os.environ.get("LOGLEVEL", "INFO").strip().upper()
    return getattr(logging, env_name, logging.INFO)


def _install_qt_message_handler() -> None:
    """Route Qt/QML/QtMultimedia C++ messages into Python logging."""
    global _QT_HANDLER_INSTALLED
    if _QT_HANDLER_INSTALLED:
        return
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    except Exception:
        return

    qt_log = logging.getLogger("qt")

    def _handler(mode, context, message: str) -> None:
        if mode == QtMsgType.QtDebugMsg:
            qt_log.debug("%s", message)
        elif mode == QtMsgType.QtInfoMsg:
            qt_log.info("%s", message)
        elif mode == QtMsgType.QtWarningMsg:
            qt_log.warning("%s", message)
        elif mode in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            qt_log.error("%s", message)
        else:
            qt_log.info("%s", message)

    qInstallMessageHandler(_handler)
    _QT_HANDLER_INSTALLED = True


def _install_excepthooks() -> None:
    """Ensure uncaught exceptions are written to the log file (critical when console=False)."""
    global _EXCEPTHOOKS_INSTALLED
    if _EXCEPTHOOKS_INSTALLED:
        return
    crash_log = logging.getLogger("uncaught")
    orig_sys = sys.excepthook

    def _sys_hook(exc_type, exc_value, exc_tb) -> None:
        crash_log.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        orig_sys(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook

    orig_thread = threading.excepthook

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        crash_log.critical(
            "Uncaught exception in thread %s",
            args.thread.name if args.thread else "unknown",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        orig_thread(args)

    threading.excepthook = _thread_hook
    _EXCEPTHOOKS_INSTALLED = True


def configure_logging(
    level: int | None = None,
    *,
    log_file: Path | None = None,
    capture_qt: bool = False,
) -> Path | None:
    """Configure root logging, optional rotating log file, and Qt message capture."""
    resolved_level = _resolve_level(level)
    formatter = logging.Formatter(_LOG_FORMAT)

    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(formatter)
        handlers.append(stream_handler)

    active_log_file: Path | None = None
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=_LOG_MAX_BYTES,
                backupCount=_LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            handlers.append(file_handler)
            active_log_file = log_file
        except OSError:
            pass

    logging.basicConfig(level=resolved_level, handlers=handlers, force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if capture_qt:
        _install_qt_message_handler()
    if active_log_file is not None:
        _install_excepthooks()
        logging.getLogger(__name__).info(
            "Logging initialized (level=%s, file=%s)",
            logging.getLevelName(resolved_level),
            active_log_file,
        )
    return active_log_file

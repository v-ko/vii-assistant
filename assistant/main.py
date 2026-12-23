import time

_T_START = time.perf_counter()

import os
import shutil
import signal
import subprocess
import sys

# Set logging level before importing anything else (especially sivkit)
os.environ.setdefault("LOGLEVEL", "INFO")

# Run via XWayland on Wayland sessions: overlays need stay-on-top/bypass-WM
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import click

from assistant.logging_config import configure_logging
from assistant.server.command_client import port_is_taken, send_command

DEFAULT_DESKTOP_SERVER_PORT = 51177


@click.command()
@click.option("--command", help="Command to send to the running instance")
@click.option("--debug", is_flag=True, help="Enable verbose DEBUG logging")
@click.option(
    "--inference-server",
    is_flag=True,
    hidden=True,
    help="Run the built-in local inference server instead of the desktop UI",
)
@click.option(
    "--inference-host",
    default="127.0.0.1",
    hidden=True,
    help="Bind host for --inference-server",
)
@click.option(
    "--inference-port",
    default=8008,
    type=int,
    hidden=True,
    help="Bind port for --inference-server",
)
@click.option(
    "--measure-command-send-time",
    is_flag=True,
    hidden=True,
    help="Show notify-send with command send timing",
)
def main(
    command,
    debug,
    inference_server,
    inference_host,
    inference_port,
    measure_command_send_time,
):
    """Screenshot Assistant with HTTP API support."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    # Built-in local inference server mode (used by frozen bundles without importing Qt).
    if inference_server:
        import logging

        configure_logging(level=logging.DEBUG if debug else None)
        from assistant.inference.server import run_server

        run_server(host=inference_host, port=inference_port)
        return

    # Fast single-instance / --command path: avoid importing PySide6 or touching
    # the desktop log file on every CLI command invocation.
    if port_is_taken(DEFAULT_DESKTOP_SERVER_PORT):
        print(f"An instance is already running on port {DEFAULT_DESKTOP_SERVER_PORT}.")

        if command:
            success = send_command(DEFAULT_DESKTOP_SERVER_PORT, command)
            if measure_command_send_time:
                elapsed_ms = (time.perf_counter() - _T_START) * 1000
                timing_msg = f"{command}: {elapsed_ms:.0f}ms"
                print(timing_msg)
                if shutil.which("notify-send"):
                    subprocess.Popen(
                        [
                            "notify-send",
                            "-t",
                            "3000",
                            "vii --command timing",
                            timing_msg,
                        ]
                    )
            sys.exit(0 if success else 1)

        else:
            from PySide6.QtWidgets import QApplication, QMessageBox

            tmp_app = QApplication(
                sys.argv
            )  # Must be present for the message box to work
            messageBox = QMessageBox()
            messageBox.critical(
                messageBox,
                "Error",
                "An instance is already running on port "
                f"{DEFAULT_DESKTOP_SERVER_PORT}.",
            )

        sys.exit(1)

    import logging

    from assistant.constants import LOGS_DIR

    configure_logging(
        level=logging.DEBUG if debug else None,
        log_file=LOGS_DIR / "vii.log",
        capture_qt=True,
    )

    # Workaround for Qt bug: QML WebEngineView renders black/stale after
    # minimize-restore with GPU RHI backends (PYSIDE-3323). Software rendering
    # is unaffected.
    if not os.environ.get("QT_QUICK_BACKEND"):
        os.environ["QT_QUICK_BACKEND"] = "software"
        logging.getLogger(__name__).info(
            "Forcing software QML backend (WebEngineView minimize-restore workaround)"
        )

    from PySide6.QtWebEngineQuick import QtWebEngineQuick

    from assistant.app.init_app import init_app
    from assistant.facade import vii
    from assistant.inference.context import ContextManager
    from assistant.server.desktop_server import DesktopServer
    from assistant.services.project_manager import ViiProjectManager

    # QtWebEngineQuick must be initialized before the QApplication
    QtWebEngineQuick.initialize()

    # Instantiate services first then inject into facade to avoid circular imports
    ctx_manager = ContextManager()
    from assistant.services.config_file_adapter import CONFIG_DIR

    vii.set_project_manager(ViiProjectManager(CONFIG_DIR, context_manager=ctx_manager))

    qt_app = init_app(vii)
    qt_app.aboutToQuit.connect(vii.stop_local_inference)

    active_inference_url = vii.sync_inference_server()

    cfg = vii.get_config()
    print(
        f"Config loaded (screen={cfg.capture_screen!r}, model={cfg.selected_model!r}, "
        f"inference_mode={cfg.inference_server_mode!r}, "
        f"inference_server={cfg.inference_server_url!r}, active={active_inference_url!r})"
    )

    # Auto-load the configured model on the inference server (after local server boots if managed)
    if cfg.selected_model and cfg.selected_model != "none":
        import asyncio
        import logging

        import sivkit

        from assistant.actions.terminal import set_model

        _startup_log = logging.getLogger(__name__)

        async def _auto_load_model() -> None:
            for _ in range(40):
                await vii.inference_client.check_status()
                if vii.inference_client.connected:
                    break
                await asyncio.sleep(0.25)
            if vii.inference_client.connected:
                target = vii.get_config().selected_model
                if target and target != "none":
                    set_model(target).catch(
                        lambda exc: _startup_log.warning(
                            "Auto-load model %r failed: %s", target, exc
                        )
                    )

        sivkit.call_delayed(lambda: asyncio.ensure_future(_auto_load_model()), 0)

    # Start desktop server on the Qt/qasync event loop
    desktop_server = DesktopServer(DEFAULT_DESKTOP_SERVER_PORT)
    desktop_server.start()
    qt_app.aboutToQuit.connect(desktop_server.stop)

    from assistant.web.background_page import PhoneBackgroundPage

    PhoneBackgroundPage(
        qt_app.view_state.phone_VS,
        f"http://127.0.0.1:{desktop_server.port}/phone-link/",
        parent=qt_app,
    )

    phone_cfg = vii.get_config().phone
    if (
        phone_cfg.get("auto_listen")
        and phone_cfg.get("service")
        and phone_cfg.get("account")
    ):
        import asyncio

        import sivkit

        from assistant.actions.phone import set_phone_listening

        async def _auto_start_phone_listener() -> None:
            for _ in range(100):
                if desktop_server.server is not None and desktop_server.server.started:
                    break
                await asyncio.sleep(0.05)
            if desktop_server.server is not None and desktop_server.server.started:
                set_phone_listening(True)

        sivkit.call_delayed(
            lambda: asyncio.ensure_future(_auto_start_phone_listener()), 0
        )

    if command:
        from assistant.actions.terminal import toggle_terminal
        from assistant.procedures.recording import toggle_recording

        fresh_start_commands = {
            "toggle_terminal": toggle_terminal,
            "toggle_recording": toggle_recording,
        }
        if command in fresh_start_commands:
            fresh_start_commands[command]()
        else:
            print(f"Command '{command}' ignored on fresh start")

    sys.exit(qt_app.exec())


if __name__ == "__main__":
    main()

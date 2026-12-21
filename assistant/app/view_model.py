"""App-level QML ViewModel.

Thin routing layer: translates QML @Slot calls into @action calls.
State lives in view state objects; mutation logic lives in
terminal_actions.
"""

from __future__ import annotations

import asyncio
import logging
import threading

from PySide6.QtCore import Property, QObject, Signal, Slot
from PySide6.QtGui import QGuiApplication

from assistant.actions.phone import toggle_phone_listening
from assistant.actions.terminal import (
    add_tool_prompt,
    attach_clipboard,
    attach_screen,
    cancel_experiment,
    generate_experiment_stats,
    new_session,
    ocr_clipboard_action,
    open_app_config,
    open_experiment_config,
    open_focus_mode_prompt,
    open_logs_folder,
    open_sessions_folder,
    random_experiment_step,
    set_max_new_tokens,
    set_model,
    set_screen,
    set_terminal_visible,
    step_experiment,
    stop_experiment,
    submit_message,
)
from assistant.facade import vii
from assistant.model_configs import AVAILABLE_MODELS, MODEL_SPECS
from assistant.procedures.app import fetch_raw_context_and_present, run_all_experiment

log = logging.getLogger(__name__)


class AppViewModel(QObject):
    """ViewModel that QML binds to. Routes slot calls to @action functions."""

    context_debug_ready = Signal(str, str)  # focus_mode, prompt_text
    screen_list_changed = Signal()
    primary_screen_changed = Signal()
    experiment_progress = Signal(int, int)  # current_step, total
    active_agent_changed = Signal(str)
    screen_share_changed = Signal()
    screen_share_status_changed = Signal()
    server_host_changed = Signal()

    # Display-friendly server label (schema stripped)
    @Property(str, notify=server_host_changed)
    def serverHost(self):
        return vii.inference_client.host_display

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._screen_share_status = ""
        self._screen_share_unsubscribe = None

    def bind_screen_share(self) -> None:
        if self._screen_share_unsubscribe is not None:
            return
        self._screen_share_unsubscribe = vii.screen_share.add_state_listener(
            lambda _state: self.screen_share_changed.emit()
        )
        self.screen_share_changed.emit()

    def _set_screen_share_status(self, message: str) -> None:
        if self._screen_share_status != message:
            self._screen_share_status = message
            self.screen_share_status_changed.emit()

    def bind_screens(self) -> None:
        """Connect to app_state.screens_changed to track primary screen."""
        vii.app.view_state.screens_changed.connect(self._on_screens_changed)

    def _on_screens_changed(self) -> None:
        self.primary_screen_changed.emit()
        self.screen_list_changed.emit()

    @Property(QObject, notify=primary_screen_changed)
    def primaryScreenInfo(self) -> QObject | None:
        return vii.app.view_state.primary_screen_info

    # ── Session / message slots ──────────────────────────────────

    @Slot()
    def hideTerminal(self):
        set_terminal_visible(False)

    @Slot()
    def newSession(self):
        new_session()

    @Slot()
    def openSessionsFolder(self):
        open_sessions_folder()

    @Slot(str)
    def submitMessage(self, text: str):
        submit_message(text)

    @Slot()
    def stopAssistant(self):
        from assistant.actions.app import stop_assistant

        stop_assistant()

    @Slot()
    def togglePhoneListening(self):
        toggle_phone_listening()

    # ── Capture slots ────────────────────────────────────────────

    @Slot()
    def ocrClipboard(self):
        ocr_clipboard_action()

    @Slot()
    def attachScreen(self):
        attach_screen()

    @Slot()
    def attachClipboard(self):
        attach_clipboard()

    # ── Settings slots ───────────────────────────────────────────

    @Slot(str)
    def setScreen(self, screen_name: str):
        set_screen(screen_name)

    @Slot(str)
    def setExecutionMode(self, mode: str):
        from assistant.facade import vii

        vii.app.view_state.settings_VS.execution_mode = mode

    @Slot(str)
    def setModel(self, model_key: str):
        set_model(model_key).catch(lambda exc: log.error("setModel failed: %s", exc))

    @Slot(int)
    def setMaxNewTokens(self, value: int):
        set_max_new_tokens(value)

    @Slot()
    def addToolPrompt(self):
        add_tool_prompt()

    @Slot(str)
    def openFocusModePrompt(self, mode_name: str):
        open_focus_mode_prompt(mode_name)

    @Slot()
    def openAppConfig(self):
        open_app_config()

    @Slot()
    def openLogsFolder(self):
        open_logs_folder()

    # ── Update slots ─────────────────────────────────────────────

    @Slot()
    def checkForUpdates(self):
        updater = getattr(vii, "_updater", None)
        if updater is None:
            return
        threading.Thread(
            target=lambda: updater.check_now(refresh=True),
            name="vii-update-check",
            daemon=True,
        ).start()

    @Slot()
    def applyUpdate(self):
        updater = getattr(vii, "_updater", None)
        if updater is None:
            return

        def _run() -> None:
            result = updater.apply_update(allow_dirty=False)
            if not result.get("ok"):
                log.warning("Vii update apply rejected/failed: %s", result)
                updater.check_now(refresh=False)

        threading.Thread(
            target=_run,
            name="vii-update-apply",
            daemon=True,
        ).start()

    # ── Experiment slots ─────────────────────────────────────────

    @Slot()
    def stepExperiment(self):
        step_experiment()

    @Slot()
    def randomExperimentStep(self):
        random_experiment_step()

    @Slot()
    def stopExperiment(self):
        stop_experiment()

    @Slot()
    def runAllExperiment(self):
        task = run_all_experiment()
        vii.experiments_manager._run_all_task = task

    @Slot()
    def cancelExperiment(self):
        cancel_experiment()

    @Slot()
    def openExperimentConfig(self):
        open_experiment_config()

    @Slot()
    def generateExperimentStats(self):
        generate_experiment_stats()

    @Slot(result=list)
    def getExperimentConfigs(self) -> list:
        from assistant.constants import EXPERIMENTS_DIR

        configs = sorted(EXPERIMENTS_DIR.glob("*.json"))
        try:
            current = vii.experiments_manager.config_path
        except RuntimeError:
            current = None
        return [
            {"name": p.stem, "path": str(p), "selected": p == current} for p in configs
        ]

    @Slot(str)
    def setExperimentConfig(self, path: str):
        from pathlib import Path

        vii.experiments_manager.config_path = Path(path)

    # ── Data queries (non-mutating, no @action needed) ───────────

    @Slot(result=list)
    def getAgents(self) -> list:
        active = vii.active_agent
        return [
            {"name": name, "selected": name == active}
            for name in vii.get_available_agents()
        ]

    @Property(str, notify=active_agent_changed)
    def activeAgent(self) -> str:
        return vii.active_agent or ""

    @Slot(str)
    def setActiveAgent(self, name: str):
        vii.set_active_agent(name)
        self.active_agent_changed.emit(name)

    @Slot(result=list)
    def getAvailableModels(self) -> list:
        pytorch_ok = vii.inference_client.pytorch_available
        result = []
        for k, v in AVAILABLE_MODELS.items():
            if not pytorch_ok and k != "none":
                spec = MODEL_SPECS.get(k, {})
                if spec.get("backend") != "llama_cpp":
                    continue
            result.append({"key": k, "displayName": v})
        return result

    @Slot(result=list)
    def getScreenList(self) -> list:
        result = []
        for i, s in enumerate(vii.app.view_state.screens):
            display = f"Screen {i + 1}: {s.width}x{s.height}"
            result.append({"name": s.name, "displayName": display})
        return result

    # ── Screen Share properties & slots ─────────────────────────

    @Property(bool, notify=screen_share_changed)
    def screenShareActive(self) -> bool:
        return vii.screen_share.state.enabled

    @Property(str, notify=screen_share_changed)
    def screenShareCode(self) -> str:
        return vii.screen_share.state.access_code

    @Property(str, notify=screen_share_changed)
    def screenShareScreen(self) -> str:
        return vii.screen_share.state.screen_name

    @Property(str, notify=screen_share_changed)
    def screenSharePromptSnippet(self) -> str:
        return vii.screen_share.agent_prompt_snippet()

    @Property(str, notify=screen_share_status_changed)
    def screenShareStatus(self) -> str:
        return self._screen_share_status

    @Slot(str)
    def attachScreenToChat(self, screen_name: str):
        """Capture the selected screen and stage it as an attachment in desktop chat."""
        target = screen_name or vii.get_config().capture_screen
        if target:
            set_screen(target)
        self._set_screen_share_status("Capturing screenshot…")

        async def _run() -> None:
            try:
                res = await vii.screen_share.capture_for_chat(
                    vii.chat_blobs, screen_name=target
                )
                if res["delivered"] > 0:
                    self._set_screen_share_status(
                        f"Attached screenshot ({res['screen']}) to chat."
                    )
                else:
                    self._set_screen_share_status(
                        "Captured screenshot, but no desktop chat is connected."
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning("attachScreenToChat failed: %s", exc)
                self._set_screen_share_status(f"Capture failed: {exc}")

        try:
            asyncio.get_running_loop().create_task(_run())
        except RuntimeError:
            self._set_screen_share_status("Capture failed: event loop is not running")

    @Slot(str)
    def startScreenShare(self, screen_name: str):
        target = screen_name or vii.get_config().capture_screen
        if target:
            set_screen(target)
        vii.screen_share.enable(target)
        self._set_screen_share_status("")

    @Slot()
    def rotateScreenShareCode(self):
        vii.screen_share.rotate_code()
        self._set_screen_share_status("Access code rotated; old key revoked.")

    @Slot()
    def revokeScreenShare(self):
        vii.screen_share.revoke()
        self._set_screen_share_status("Screen access revoked.")

    @Slot(str)
    def copyToClipboard(self, text: str):
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None and text:
            clipboard.setText(text)
            self._set_screen_share_status("Copied to clipboard.")

    # ── Debug ────────────────────────────────────────────────────

    @Slot()
    def showScreenDebug(self):
        from assistant.actions.debug import show_screen_debug

        show_screen_debug()

    @Slot(str)
    def fetchContextDebug(self, focus_mode: str):
        """Fetch the context prompt for a focus mode from the server."""
        fetch_raw_context_and_present(focus_mode).catch(
            lambda exc: log.error("fetchContextDebug failed: %s", exc)
        )

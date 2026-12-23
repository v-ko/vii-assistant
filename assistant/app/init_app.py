"""One-shot app initialization — services, view models, and Qt app for the assistant."""

from __future__ import annotations

import sys
from importlib import metadata as importlib_metadata
from typing import Any

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from sivkit.storage.starlette_sync import StarletteSyncEndpoint
from sivkit.updater import UpdateClient

from assistant.actions.recording import set_call_active, set_transcribing_active
from assistant.actions.terminal import toggle_terminal
from assistant.agents.dictation import PhoneDictationService
from assistant.agents.service import AgentSessionService
from assistant.agents.t3_backend import T3Backend
from assistant.agents.voice_replies import (
    InferenceServerTtsSynthesizer,
    VoiceReplyService,
)
from assistant.app.headless_app import ViiHeadlessApp
from assistant.app.qml_app import ViiQmlApp
from assistant.app.view_state import AppViewState
from assistant.components.chat_window.hub import DesktopChatHub
from assistant.constants import MAX_SAVED_RECORDINGS, PACKAGE_DIR, RECORDINGS_DIR
from assistant.procedures.recording import toggle_recording
from assistant.procedures.snippet import handle_snippet_result, start_snippet
from assistant.projections import project_inference_status
from assistant.services.audio_recording import AudioRecordingService
from assistant.services.experiments_manager import ExperimentsManager
from assistant.services.global_hotkeys import (
    GLOBAL_HOTKEYS_SUPPORTED,
    GlobalHotkeyService,
)
from assistant.services.screen_share import ScreenShareService
from assistant.services.spectrum_meter import SpectrumMeter
from assistant.services.transcription_chunking import (
    CHUNK_DURATION_S,
    OVERLAP_DURATION_S,
)
from assistant.services.transcription_lock import transcription_lock
from assistant.services.transcription_orchestrator import TranscriptionOrchestrator


class _UpdateSignalBridge(QObject):
    """Thread-safe queued bridge from UpdateClient's polling thread to the Qt main thread."""

    status_received = Signal(object)


def _wire_updater(facade, app_state, qt_app: ViiQmlApp) -> None:
    """Create and start sivkit.updater.UpdateClient and mirror status into update_status_VS."""
    try:
        app_version = importlib_metadata.version("vii-assistant")
    except importlib_metadata.PackageNotFoundError:
        app_version = "0.1.0"

    client = UpdateClient.from_env(
        "vii-assistant",
        repo_dir=PACKAGE_DIR.parent,
        build_info_path=(
            PACKAGE_DIR / "_build_info.json" if getattr(sys, "frozen", False) else None
        ),
        env_prefix="VII",
        version=app_version,
    )
    facade._updater = client
    app_state.update_status_VS.apply_status(client.status)

    bridge = _UpdateSignalBridge(parent=qt_app)
    bridge.status_received.connect(
        app_state.update_status_VS.apply_status,
        Qt.ConnectionType.QueuedConnection,
    )
    qt_app._update_signal_bridge = bridge
    client.add_listener(bridge.status_received.emit)
    client.start_polling()
    qt_app.aboutToQuit.connect(client.stop_polling)


def _wire_inference_status(
    facade, app_state, *, auto_start_session: bool, terminal_state=None
) -> None:
    """Connect the inference client's status to the view state.

    Projects status changes onto ``inference_status_VS`` and starts the
    service-owned poll loop. When *auto_start_session* is set, the loaded
    transition also starts a session (GUI policy). When *terminal_state* is
    provided, polling pauses while that terminal window is hidden.
    """
    client = facade.inference_client

    def _on_status_changed() -> None:
        prev_state = app_state.inference_status_VS.model_state
        project_inference_status(client, app_state)
        if not auto_start_session:
            return
        if client.model_state == "loaded" and prev_state != "loaded":
            settings = app_state.settings_VS
            if settings.session_state != "started":
                capture = app_state.capture_screen_info
                screen_name = capture.name if capture else ""
                facade.project_manager.start_session(screen_name=screen_name)

    client.set_on_status_changed(_on_status_changed)
    if terminal_state is not None:
        client.set_terminal_state(terminal_state)
    client.start_status_polling()


def _wire_phone_dictation_overlay(
    dictation: PhoneDictationService, qt_app: ViiQmlApp
) -> None:
    """Show the red phone spectrum overlay on desktop while phone dictation is active."""
    meter = SpectrumMeter()

    def on_listening(active: bool) -> None:
        if active:
            meter.reset()
        set_call_active(active)

    def on_audio(pcm: bytes) -> None:
        levels = meter.feed_pcm(pcm)
        if levels is not None:
            qt_app.recording_overlay_view_model.set_bar_levels(levels)

    dictation.on_listening_changed = on_listening
    dictation.on_transcribing_changed = set_transcribing_active
    dictation.on_audio = on_audio


def init_app(facade) -> ViiQmlApp:
    """Instantiate the Qt app, all services/view models, and wire projectors.

    Must be called after set_project_manager().
    """
    # Phase 1: Create app (minimal — no QML loaded yet)
    app_state = AppViewState()
    qt_app = ViiQmlApp(app_state)
    facade._app = qt_app  # facade available to services

    # Phase 2: Services (can access vii.app freely now)
    facade._experiments_manager = ExperimentsManager(
        app_view_model=qt_app.app_view_model
    )

    cfg = facade.get_config()
    facade._audio_recording_service = AudioRecordingService(
        overlay_view_model=qt_app.recording_overlay_view_model,
        chunk_duration_s=CHUNK_DURATION_S,
        overlap_duration_s=OVERLAP_DURATION_S,
        selected_device_id=cfg.input_device,
        max_saved_recordings=cfg.max_saved_recordings,
    )
    qt_app.aboutToQuit.connect(facade._audio_recording_service.shutdown)
    QTimer.singleShot(1500, facade._audio_recording_service.warmup)
    # ARS reacts to input device changes via VS signal
    app_state.settings_modal_VS.transcription_section_vs.selected_input_device_changed.connect(
        lambda: setattr(
            facade._audio_recording_service,
            "selected_device_id",
            app_state.settings_modal_VS.transcription_section_vs.selected_input_device,
        )
    )
    facade._transcription_orchestrator = TranscriptionOrchestrator(
        facade.inference_client
    )
    facade._transcription_orchestrator.set_on_transcribing_changed(
        set_transcribing_active
    )

    def _persist_agent_defaults(defaults: dict[str, str]) -> None:
        current = facade.get_config()
        current.agent_defaults = dict(defaults)
        facade.update_config(current)

    agent_sessions = AgentSessionService(
        initial_defaults=cfg.agent_defaults,
        on_defaults_changed=_persist_agent_defaults,
    )
    agent_sessions.add_backend(
        T3Backend(events=agent_sessions.events_for("t3")), default=True
    )
    facade._agent_sessions = agent_sessions
    facade._agent_sync_endpoint = StarletteSyncEndpoint(
        agent_sessions.store, role="authority"
    )
    facade._phone_dictation = PhoneDictationService(
        facade.inference_client,
        lock=transcription_lock,
        blob_store=facade.chat_blobs,
        recordings_dir=RECORDINGS_DIR,
        max_saved_recordings=cfg.max_saved_recordings,
    )

    def _sync_max_saved_recordings() -> None:
        count = (
            app_state.settings_modal_VS.transcription_section_vs.max_saved_recordings
        )
        facade._audio_recording_service.max_saved_recordings = count
        facade._phone_dictation.max_saved_recordings = count

    app_state.settings_modal_VS.transcription_section_vs.max_saved_recordings_changed.connect(
        _sync_max_saved_recordings
    )
    voice_replies = VoiceReplyService(
        agent_sessions,
        facade.chat_blobs,
        synthesizer=InferenceServerTtsSynthesizer(facade.inference_client),
        fcm_push=facade.fcm_push,
    )
    facade._voice_replies = voice_replies
    screen_share = ScreenShareService(initial_screen=cfg.capture_screen)
    facade._screen_share = screen_share
    app_state.settings_VS.capture_screen_changed.connect(screen_share.set_screen)
    facade._desktop_chat_hub = DesktopChatHub(
        qt_app.chat_state,
        open_url_fn=qt_app.chat_controller.openInSystemBrowser,
    )

    def _prepare_voice_prompt(
        sid: str, text: str, voice: bool, interrupted_tail: str | None
    ) -> tuple[str, Any]:
        outgoing, pending_tail = voice_replies.prepare_prompt_with_ack(
            sid, text, voice=voice, interrupted_tail=interrupted_tail
        )
        return outgoing, (
            lambda: voice_replies.ack_prompt_sent(sid, pending_tail, voice=voice)
        )

    agent_sessions.set_prompt_preprocessor(_prepare_voice_prompt)
    _wire_phone_dictation_overlay(facade._phone_dictation, qt_app)
    agent_sessions.start()

    # Cross-vertical wiring
    qt_app.snippet_view_model.region_captured.connect(handle_snippet_result)

    # Phase 3: Load UI (all services ready — QML slots won't crash)
    qt_app.init_ui()

    # Phase 4: Wire projectors
    facade.init_qt_app()

    # Phase 4b: Windows global hotkeys (no-op on Linux)
    if GLOBAL_HOTKEYS_SUPPORTED:
        hotkey_service = GlobalHotkeyService(
            {
                "toggle_recording": toggle_recording,
                "toggle_terminal": toggle_terminal,
                "snippet": start_snippet,
            }
        )
        facade._global_hotkeys = hotkey_service
        hotkeys_vs = app_state.settings_modal_VS.hotkeys_section_vs

        def _apply_hotkeys() -> None:
            hotkeys_vs.errors = hotkey_service.apply_bindings(hotkeys_vs.bindings)

        hotkeys_vs.bindings_changed.connect(_apply_hotkeys)
        _apply_hotkeys()
        qt_app.aboutToQuit.connect(hotkey_service.shutdown)

    # Phase 5: Inference status — service-owned polling + session policy
    _wire_inference_status(
        facade,
        app_state,
        auto_start_session=True,
        terminal_state=qt_app.terminal_state,
    )

    # Phase 5b: App update polling (sivkit.updater)
    _wire_updater(facade, app_state, qt_app)
    return qt_app


def init_headless(facade) -> ViiHeadlessApp:
    """Minimal init for headless experiment runs.

    Creates the GUI-free Qt app and the experiments manager only — no QML,
    services, or projectors. Must be called after set_project_manager().
    """
    app = ViiHeadlessApp(AppViewState())
    facade._app = app
    facade._experiments_manager = ExperimentsManager(app_view_model=app.app_view_model)
    # Service-owned status polling keeps inference_status_VS fresh; no session
    # policy in headless — the experiment runner waits on the model state itself.
    _wire_inference_status(facade, app.view_state, auto_start_session=False)
    return app

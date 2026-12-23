from __future__ import annotations

import json
from typing import TYPE_CHECKING

from PySide6.QtGui import QGuiApplication, QScreen
from sivkit.storage.delta import Delta
from sivkit.storage.in_memory_store import InMemoryStore
from sivkit.storage.origin import Origin

from assistant.constants import AGENTS_DIR, EXPERIMENTS_DIR
from assistant.inference_client import InferenceServerClient
from assistant.model.app_config import ViiConfig, normalize_inference_server_mode
from assistant.model.experiment_config import ExperimentConfig
from assistant.projections import (
    project_config,
    project_context_delta_to_view,
    reset_asr_models,
    reset_llama_runtime,
)
from assistant.services.config_file_adapter import CONFIG_FILE, ConfigFileAdapter
from assistant.services.global_hotkeys import DEFAULT_HOTKEYS
from assistant.services.local_inference_supervisor import LocalInferenceSupervisor
from assistant.utils.misc import get_screen_by_name

if TYPE_CHECKING:
    from sivkit.storage.blob_store import BlobStore
    from sivkit.storage.starlette_sync import StarletteSyncEndpoint
    from sivkit.updater import UpdateClient

    from assistant.agents.dictation import PhoneDictationService
    from assistant.agents.service import AgentSessionService
    from assistant.agents.voice_replies import VoiceReplyService
    from assistant.app.qml_app import ViiQmlApp
    from assistant.components.chat_window.hub import DesktopChatHub
    from assistant.services.audio_recording import AudioRecordingService
    from assistant.services.experiments_manager import ExperimentsManager
    from assistant.services.fcm_push import FcmPushService
    from assistant.services.project_manager import SessionManager, ViiProjectManager
    from assistant.services.screen_share import ScreenShareService
    from assistant.services.transcription_orchestrator import TranscriptionOrchestrator

import logging

log = logging.getLogger(__name__)


class Facade:
    _app: ViiQmlApp | None = None
    _project_manager: ViiProjectManager | None = None
    _session_manager: SessionManager | None = None
    _experiments_manager: ExperimentsManager | None = None
    _audio_recording_service: AudioRecordingService | None = None
    _transcription_orchestrator: TranscriptionOrchestrator | None = None
    _agent_sessions: AgentSessionService | None = None
    _agent_sync_endpoint: StarletteSyncEndpoint | None = None
    _phone_dictation: PhoneDictationService | None = None
    _voice_replies: VoiceReplyService | None = None
    _screen_share: ScreenShareService | None = None
    _desktop_chat_hub: DesktopChatHub | None = None
    _fcm_push: FcmPushService | None = None
    _chat_blobs: BlobStore | None = None
    _updater: UpdateClient | None = None

    def __init__(self):
        self._config_store = InMemoryStore()
        self._load_config()
        self._config_file_adapter = ConfigFileAdapter(self._config_store)
        self._config_store.add_on_changes_callback(
            self._config_file_adapter.on_store_changed
        )
        self._session_manager = None
        self._local_inference: LocalInferenceSupervisor | None = None
        self._last_inference_target: tuple[str, str] | None = None
        from assistant.constants import INFERENCE_HTTP_BASE

        cfg = self.get_config()
        initial_url = (
            cfg.inference_server_url
            if cfg.inference_server_mode == "remote" and cfg.inference_server_url
            else INFERENCE_HTTP_BASE
        )
        self.inference_client = InferenceServerClient(base_url=initial_url)
        self._active_agent: str | None = None

    def _load_config(self) -> None:
        """Load config from disk into the store."""
        import os

        config_data: dict = {}
        if CONFIG_FILE.exists():
            try:
                config_data = json.loads(CONFIG_FILE.read_text())
            except (json.JSONDecodeError, IOError) as e:
                log.error("Failed to read config: %s", e)

        if "inference_server_url" in config_data:
            inference_url = (
                str(config_data.get("inference_server_url") or "").strip().rstrip("/")
            )
        else:
            inference_url = (
                os.environ.get("VII_ASSISTANT_SERVER", "").strip().rstrip("/")
            )
        inference_mode = normalize_inference_server_mode(
            config_data.get("inference_server_mode"),
            fallback_url=inference_url,
        )
        entity = ViiConfig(
            capture_screen=config_data.get("capture_screen", ""),
            selected_model=config_data.get("selected_model", ""),
            max_new_tokens=int(config_data.get("max_new_tokens", 4096)),
            transcription=config_data.get("transcription", {"input_device": ""}),
            phone={
                "service": "",
                "account": "",
                "password": "",
                "device": None,
                "auto_listen": False,
                **(config_data.get("phone") or {}),
            },
            agent_defaults=config_data.get("agent_defaults", {}),
            inference_server_mode=inference_mode,
            inference_server_url=inference_url,
            hotkeys={
                **DEFAULT_HOTKEYS,
                **(config_data.get("hotkeys") or {}),
            },
        )
        self._config_store.insert_one(entity)

        # Load available experiment configs from filesystem
        for path in sorted(EXPERIMENTS_DIR.glob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (json.JSONDecodeError, IOError) as e:
                log.error("Failed to read experiment config %s: %s", path, e)
                continue
            self._config_store.insert_one(
                ExperimentConfig(
                    id=ExperimentConfig.id_for_path(path.stem),
                    name=data.get("name", path.stem),
                    path=str(path),
                    data_loader=data.get("data_loader", ""),
                    prompt=data.get("prompt", ""),
                    dataset_path=data.get("dataset_path", ""),
                    prompt_template=data.get("prompt_template", ""),
                    generation_params=data.get("generation_params", {}),
                    resolution=data.get("resolution"),
                    start_index=data.get("start_index"),
                    end_index=data.get("end_index"),
                    stream=data.get("stream", True),
                    chat_template_params=data.get("chat_template_params", {}),
                    extraction=data.get("extraction", "response"),
                    focus_mode=data.get("focus_mode", "main"),
                    max_turns=data.get("max_turns") or {},
                )
            )

    def sync_inference_server(self) -> str:
        """Ensure the built-in local inference server matches current config.

        When ``cfg.inference_server_mode == "local"``, starts (or keeps) the
        managed local server and points ``inference_client`` at it while
        preserving any saved ``cfg.inference_server_url``.
        When ``"remote"``, stops the managed local server (if running) and
        points ``inference_client`` at ``cfg.inference_server_url``.
        """
        cfg = self.get_config()
        configured_url = (cfg.inference_server_url or "").strip().rstrip("/")
        mode = normalize_inference_server_mode(
            cfg.inference_server_mode, fallback_url=configured_url
        )
        if mode == "remote":
            self.stop_local_inference()
            target_url = configured_url
        else:
            if self._local_inference is None:
                from assistant.constants import LOGS_DIR

                self._local_inference = LocalInferenceSupervisor(
                    log_path=LOGS_DIR / "inference-server.log"
                )
            target_url = self._local_inference.ensure_started()

        self._last_inference_target = (mode, configured_url)
        if self.inference_client.base_url != target_url:
            self.inference_client.base_url = target_url
            self.inference_client._set_status(False, "unknown", "")
        if self._app is not None:
            server_vs = self._app.view_state.settings_modal_VS.server_section_vs
            server_vs.inference_server_mode = mode
            server_vs.active_server_url = target_url
            server_vs.using_local_server = mode == "local"
            self._app.app_view_model.server_host_changed.emit()
        return target_url

    def stop_local_inference(self) -> None:
        """Stop the managed local inference server subprocess if running."""
        if self._local_inference is not None:
            self._local_inference.stop()

    # --- explicit service setters (must be called early in main) ---------
    def set_project_manager(self, manager: ViiProjectManager) -> None:
        self._project_manager = manager

    # --- Agent management -------------------------------------------------
    def get_available_agents(self) -> list[str]:
        """Return sorted list of agent folder names."""
        if not AGENTS_DIR.exists():
            return []
        return sorted(d.name for d in AGENTS_DIR.iterdir() if d.is_dir())

    @property
    def active_agent(self) -> str | None:
        """Return the currently active agent name, defaulting to the first available."""
        if self._active_agent is None:
            agents = self.get_available_agents()
            if agents:
                self._active_agent = agents[0]
        return self._active_agent

    def set_active_agent(self, name: str) -> None:
        """Set the active agent by folder name."""
        self._active_agent = name

    @property
    def app(self) -> ViiQmlApp:
        if self._app is None:
            raise RuntimeError("Qt app instance not set")
        return self._app

    def get_config(self) -> ViiConfig:
        cfg = self._config_store.find_one(id="app-config")
        assert cfg is not None
        return cfg

    def update_config(self, entity: ViiConfig) -> None:
        self._config_store.update_one(entity)

    def get_experiment_configs(self) -> list[ExperimentConfig]:
        """Return all available experiment configs from the store."""
        return list(self._config_store.find(type=ExperimentConfig))

    def get_experiment_config(self, config_id: str) -> ExperimentConfig | None:
        """Look up a single experiment config by ID."""
        return self._config_store.find_one(id=config_id)

    @property
    def project_manager(self) -> ViiProjectManager:
        if self._project_manager is None:
            raise RuntimeError(
                "Project manager not set; call setProjectManager in main"
            )
        return self._project_manager

    @property
    def experiments_manager(self) -> ExperimentsManager:
        if self._experiments_manager is None:
            raise RuntimeError(
                "Experiments manager not initialized; call init_app() first"
            )
        return self._experiments_manager

    @property
    def audio_recording_service(self) -> AudioRecordingService:
        if self._audio_recording_service is None:
            raise RuntimeError(
                "Audio recording service not initialized; call init_app() first"
            )
        return self._audio_recording_service

    @property
    def transcription_orchestrator(self) -> TranscriptionOrchestrator:
        if self._transcription_orchestrator is None:
            raise RuntimeError(
                "Transcription orchestrator not initialized; call init_app() first"
            )
        return self._transcription_orchestrator

    @property
    def agent_sessions(self) -> AgentSessionService:
        if self._agent_sessions is None:
            raise RuntimeError(
                "Agent session service not initialized; call init_app() first"
            )
        return self._agent_sessions

    @property
    def agent_sync_endpoint(self) -> StarletteSyncEndpoint:
        if self._agent_sync_endpoint is None:
            raise RuntimeError(
                "Agent sync endpoint not initialized; call init_app() first"
            )
        return self._agent_sync_endpoint

    @property
    def phone_dictation(self) -> PhoneDictationService:
        if self._phone_dictation is None:
            raise RuntimeError(
                "Phone dictation service not initialized; call init_app() first"
            )
        return self._phone_dictation

    @property
    def voice_replies(self) -> VoiceReplyService:
        if self._voice_replies is None:
            raise RuntimeError(
                "Voice replies service not initialized; call init_app() first"
            )
        return self._voice_replies

    @property
    def screen_share(self) -> ScreenShareService:
        if self._screen_share is None:
            from assistant.services.screen_share import ScreenShareService

            self._screen_share = ScreenShareService(
                initial_screen=self.get_config().capture_screen
            )
        return self._screen_share

    @property
    def fcm_push(self) -> FcmPushService:
        if self._fcm_push is None:
            from assistant.actions.phone import save_phone_push_token
            from assistant.services.fcm_push import FcmPushService

            self._fcm_push = FcmPushService(
                get_phone_config=lambda: self.get_config().phone,
                on_token_unregistered=lambda: save_phone_push_token(None),
            )
        return self._fcm_push

    @property
    def chat_blobs(self) -> BlobStore:
        if self._chat_blobs is None:
            from sivkit.storage.blob_store import BlobStore

            from assistant.constants import CHAT_BLOBS_DIR

            self._chat_blobs = BlobStore(CHAT_BLOBS_DIR)
        return self._chat_blobs

    # Model/client selection removed; single client in use.

    def init_qt_app(self) -> None:
        if self._app is None:
            raise RuntimeError("Qt app must be created before init_qt_app")

        app_state = self._app.view_state
        settings_state = app_state.settings_VS

        # Register context store projector
        ctx_mgr = self.project_manager.context_manager
        context_vs = app_state.context_VS

        def _on_context_changed(delta: Delta, origin: Origin | None = None) -> None:
            project_context_delta_to_view(delta, origin, ctx_mgr, context_vs)

        ctx_mgr._store.add_on_changes_callback(_on_context_changed)

        # Register config projector — fires on every config store change
        settings_modal_vs = app_state.settings_modal_VS
        ts_vs = settings_modal_vs.transcription_section_vs
        phone_vs = settings_modal_vs.phone_section_vs
        server_vs = settings_modal_vs.server_section_vs
        hotkeys_vs = settings_modal_vs.hotkeys_section_vs

        def _on_config_changed(delta: Delta, origin: Origin | None = None) -> None:
            cfg = self.get_config()
            configured_url = (cfg.inference_server_url or "").strip().rstrip("/")
            mode = normalize_inference_server_mode(
                cfg.inference_server_mode, fallback_url=configured_url
            )
            target_key = (mode, configured_url)
            if (
                self._last_inference_target is not None
                and target_key != self._last_inference_target
            ):
                prev_url = self.inference_client.base_url
                new_url = self.sync_inference_server()
                if new_url != prev_url:
                    reset_asr_models(settings_modal_vs.asr_models_section_vs)
                    reset_llama_runtime(settings_modal_vs.llama_runtime_section_vs)
            project_config(
                cfg,
                settings_state,
                ts_vs,
                phone_vs,
                server_vs,
                hotkeys_vs,
                active_server_url=self.inference_client.base_url,
            )

        self._config_store.add_on_changes_callback(_on_config_changed)

        # Ensure a valid capture screen exists in config
        cfg = self.get_config()
        capture_screen = cfg.capture_screen
        if not capture_screen or get_screen_by_name(capture_screen) is None:
            default_screen = self.get_default_screen()
            capture_screen = default_screen.name()
            cfg.capture_screen = capture_screen
            self.update_config(cfg)  # triggers projector

        # Ensure a valid experiment config is selected
        if not settings_state.selected_experiment_config:
            configs = list(self._config_store.find(type=ExperimentConfig))
            if configs:
                settings_state.selected_experiment_config = configs[0].path

        # Run projector once for initial seeding
        project_config(
            self.get_config(),
            settings_state,
            ts_vs,
            phone_vs,
            server_vs,
            hotkeys_vs,
            active_server_url=self.inference_client.base_url,
        )

        settings_state._project_manager = self.project_manager
        settings_state.reload_project_documents()

        # Initialize overlay (view-layer setup)
        if not capture_screen:
            raise RuntimeError("No screen configured in settings")
        if get_screen_by_name(capture_screen) is None:
            raise RuntimeError(f"Configured screen '{capture_screen}' not found")
        self._app.bind_screen_overlay(capture_screen)

    def get_default_screen(self) -> QScreen:
        """Get the default screen (second to primary if available)."""
        screens = QGuiApplication.screens()
        if len(screens) > 1:
            primary = QGuiApplication.primaryScreen()
            screens.remove(primary)
        return screens[0]  # First non-primary screen


vii = Facade()


def raise_on_session_inactive() -> None:
    """Raise if the session is not started. Use at user-facing entry points."""
    state = vii.app.view_state.settings_VS.session_state
    if state != "started":
        raise RuntimeError(
            f"Cannot modify context: session is '{state}', not 'started'."
        )

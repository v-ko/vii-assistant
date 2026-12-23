from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from assistant.constants import MAX_SAVED_RECORDINGS


class TranscriptionSectionViewState(QObject):
    """State for the transcription section in the settings modal."""

    sample_file_progress_changed = Signal()
    available_input_devices_changed = Signal()
    selected_input_device_changed = Signal()
    max_saved_recordings_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sample_file_progress: float | None = None
        self._available_input_devices: list[dict[str, str]] = []
        self._selected_input_device: str = ""
        self._max_saved_recordings: int = MAX_SAVED_RECORDINGS

    @property
    def sample_file_progress(self) -> float | None:
        return self._sample_file_progress

    @sample_file_progress.setter
    def sample_file_progress(self, value: float | None) -> None:
        if self._sample_file_progress == value:
            return
        self._sample_file_progress = value
        self.sample_file_progress_changed.emit()

    @property
    def available_input_devices(self) -> list[dict[str, str]]:
        return self._available_input_devices

    @available_input_devices.setter
    def available_input_devices(self, value: list[dict[str, str]]) -> None:
        self._available_input_devices = value
        self.available_input_devices_changed.emit()

    @property
    def selected_input_device(self) -> str:
        return self._selected_input_device

    @selected_input_device.setter
    def selected_input_device(self, value: str) -> None:
        if self._selected_input_device == value:
            return
        self._selected_input_device = value
        self.selected_input_device_changed.emit()

    @property
    def max_saved_recordings(self) -> int:
        return self._max_saved_recordings

    @max_saved_recordings.setter
    def max_saved_recordings(self, value: int) -> None:
        clamped = max(0, int(value))
        if self._max_saved_recordings == clamped:
            return
        self._max_saved_recordings = clamped
        self.max_saved_recordings_changed.emit()


class PhoneSectionViewState(QObject):
    """State for the phone section in the settings modal."""

    account_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._account: dict = {}

    @property
    def account(self) -> dict:
        return self._account

    @account.setter
    def account(self, value: dict) -> None:
        if self._account == value:
            return
        self._account = value
        self.account_changed.emit()


class ServerSectionViewState(QObject):
    """State for the server section in the settings modal."""

    inference_server_mode_changed = Signal()
    inference_server_url_changed = Signal()
    active_server_url_changed = Signal()
    using_local_server_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._inference_server_mode: str = "local"
        self._inference_server_url: str = ""
        self._active_server_url: str = ""
        self._using_local_server: bool = True

    @property
    def inference_server_mode(self) -> str:
        return self._inference_server_mode

    @inference_server_mode.setter
    def inference_server_mode(self, value: str) -> None:
        if self._inference_server_mode == value:
            return
        self._inference_server_mode = value
        self.inference_server_mode_changed.emit()

    @property
    def inference_server_url(self) -> str:
        return self._inference_server_url

    @inference_server_url.setter
    def inference_server_url(self, value: str) -> None:
        if self._inference_server_url == value:
            return
        self._inference_server_url = value
        self.inference_server_url_changed.emit()

    @property
    def active_server_url(self) -> str:
        return self._active_server_url

    @active_server_url.setter
    def active_server_url(self, value: str) -> None:
        if self._active_server_url == value:
            return
        self._active_server_url = value
        self.active_server_url_changed.emit()

    @property
    def using_local_server(self) -> bool:
        return self._using_local_server

    @using_local_server.setter
    def using_local_server(self, value: bool) -> None:
        if self._using_local_server == value:
            return
        self._using_local_server = value
        self.using_local_server_changed.emit()


class LlamaRuntimeSectionViewState(QObject):
    """State for the llama-server VLM runtime in the settings modal."""

    runtime_changed = Signal()
    error_message_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._runtime: dict = {}
        self._error_message: str = ""

    @property
    def runtime(self) -> dict:
        return self._runtime

    @runtime.setter
    def runtime(self, value: dict) -> None:
        if self._runtime == value:
            return
        self._runtime = dict(value)
        self.runtime_changed.emit()

    @property
    def error_message(self) -> str:
        return self._error_message

    @error_message.setter
    def error_message(self, value: str) -> None:
        if self._error_message == value:
            return
        self._error_message = value
        self.error_message_changed.emit()


class AsrModelsSectionViewState(QObject):
    """State for ASR model downloads and active selection in the settings modal."""

    models_changed = Signal()
    active_model_changed = Signal()
    activating_model_changed = Signal()
    error_message_changed = Signal()
    downloading_count_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._models: list[dict] = []
        self._active_model: str = ""
        self._activating_model: str = ""
        self._error_message: str = ""
        self._downloading_count: int = 0

    @property
    def models(self) -> list[dict]:
        return self._models

    @models.setter
    def models(self, value: list[dict]) -> None:
        if self._models == value:
            return
        self._models = value
        self.models_changed.emit()

    @property
    def active_model(self) -> str:
        return self._active_model

    @active_model.setter
    def active_model(self, value: str) -> None:
        if self._active_model == value:
            return
        self._active_model = value
        self.active_model_changed.emit()

    @property
    def activating_model(self) -> str:
        return self._activating_model

    @activating_model.setter
    def activating_model(self, value: str) -> None:
        if self._activating_model == value:
            return
        self._activating_model = value
        self.activating_model_changed.emit()

    @property
    def error_message(self) -> str:
        return self._error_message

    @error_message.setter
    def error_message(self, value: str) -> None:
        if self._error_message == value:
            return
        self._error_message = value
        self.error_message_changed.emit()

    @property
    def downloading_count(self) -> int:
        return self._downloading_count

    @downloading_count.setter
    def downloading_count(self, value: int) -> None:
        if self._downloading_count == value:
            return
        self._downloading_count = value
        self.downloading_count_changed.emit()


class HotkeysSectionViewState(QObject):
    """State for Windows global hotkeys in the settings modal."""

    bindings_changed = Signal()
    errors_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bindings: dict[str, str] = {}
        self._errors: dict[str, str] = {}

    @property
    def bindings(self) -> dict[str, str]:
        return self._bindings

    @bindings.setter
    def bindings(self, value: dict[str, str]) -> None:
        if self._bindings == value:
            return
        self._bindings = dict(value)
        self.bindings_changed.emit()

    @property
    def errors(self) -> dict[str, str]:
        return self._errors

    @errors.setter
    def errors(self, value: dict[str, str]) -> None:
        if self._errors == value:
            return
        self._errors = dict(value)
        self.errors_changed.emit()


class SettingsModalViewState(QObject):
    """Top-level view state for the settings modal."""

    visible_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.transcription_section_vs = TranscriptionSectionViewState(parent=self)
        self.phone_section_vs = PhoneSectionViewState(parent=self)
        self.server_section_vs = ServerSectionViewState(parent=self)
        self.asr_models_section_vs = AsrModelsSectionViewState(parent=self)
        self.llama_runtime_section_vs = LlamaRuntimeSectionViewState(parent=self)
        self.hotkeys_section_vs = HotkeysSectionViewState(parent=self)
        self._visible: bool = False

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        if self._visible == value:
            return
        self._visible = value
        self.visible_changed.emit(value)

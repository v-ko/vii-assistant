from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class TranscriptionSectionViewState(QObject):
    """State for the transcription section in the settings modal."""

    sample_file_progress_changed = Signal()
    available_input_devices_changed = Signal()
    selected_input_device_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sample_file_progress: float | None = None
        self._available_input_devices: list[dict[str, str]] = []
        self._selected_input_device: str = ""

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

    inference_server_url_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._inference_server_url: str = ""

    @property
    def inference_server_url(self) -> str:
        return self._inference_server_url

    @inference_server_url.setter
    def inference_server_url(self, value: str) -> None:
        if self._inference_server_url == value:
            return
        self._inference_server_url = value
        self.inference_server_url_changed.emit()


class SettingsModalViewState(QObject):
    """Top-level view state for the settings modal."""

    visible_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.transcription_section_vs = TranscriptionSectionViewState(parent=self)
        self.phone_section_vs = PhoneSectionViewState(parent=self)
        self.server_section_vs = ServerSectionViewState(parent=self)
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

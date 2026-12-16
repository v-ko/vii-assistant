from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class RecordingOverlayViewState(QObject):
    """State for the recording overlay UI.

    Contains only mode flags — no spectrum data.
    Spectrum goes directly to the view model (transient visualization).
    """

    recording_arming_changed = Signal(bool)
    recording_active_changed = Signal(bool)
    transcribing_active_changed = Signal(bool)
    call_active_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._recording_arming: bool = False
        self._recording_active: bool = False
        self._transcribing_active: bool = False
        self._call_active: bool = False

    @property
    def recording_arming(self) -> bool:
        """Microphone is opening / waiting for the first audio samples."""
        return self._recording_arming

    @recording_arming.setter
    def recording_arming(self, value: bool) -> None:
        if self._recording_arming == value:
            return
        self._recording_arming = value
        self.recording_arming_changed.emit(value)

    @property
    def recording_active(self) -> bool:
        return self._recording_active

    @recording_active.setter
    def recording_active(self, value: bool) -> None:
        if self._recording_active == value:
            return
        self._recording_active = value
        self.recording_active_changed.emit(value)

    @property
    def transcribing_active(self) -> bool:
        return self._transcribing_active

    @transcribing_active.setter
    def transcribing_active(self, value: bool) -> None:
        if self._transcribing_active == value:
            return
        self._transcribing_active = value
        self.transcribing_active_changed.emit(value)

    @property
    def call_active(self) -> bool:
        """Desktop is receiving and transcribing phone microphone audio."""
        return self._call_active

    @call_active.setter
    def call_active(self, value: bool) -> None:
        if self._call_active == value:
            return
        self._call_active = value
        self.call_active_changed.emit(value)

    @property
    def ui_mode(self) -> str:
        """Derived display mode: 'call' | 'recording' | 'arming' | 'transcribing' | 'idle'."""
        if self._call_active:
            return "call"
        if self._recording_active:
            return "recording"
        if self._recording_arming:
            return "arming"
        if self._transcribing_active:
            return "transcribing"
        return "idle"

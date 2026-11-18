from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from sivkit.platform.qt_widgets import Property


class PhoneViewState(QObject):
    """Whether vii listens for calls from the phone, and the last call status."""

    listening_changed = Signal(bool)
    status_changed = Signal(str)
    pairing_changed = Signal(bool)
    pairing_text_changed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._listening = False
        self._status = "off"
        self._pairing = False
        self._pairing_text = ""

    @Property(bool, notify=listening_changed)
    def listening(self) -> bool:
        return self._listening

    @listening.setter
    def listening(self, value: bool) -> None:
        if self._listening == value:
            return
        self._listening = value
        self.listening_changed.emit(value)

    @Property(str, notify=status_changed)
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        if self._status == value:
            return
        self._status = value
        self.status_changed.emit(value)

    # The page starts in pairing mode and accepts one pairing request.
    @Property(bool, notify=pairing_changed)
    def pairing(self) -> bool:
        return self._pairing

    @pairing.setter
    def pairing(self, value: bool) -> None:
        if self._pairing == value:
            return
        self._pairing = value
        self.pairing_changed.emit(value)

    # Empty until the page in pairing mode reports it.
    @Property(str, notify=pairing_text_changed)
    def pairing_text(self) -> str:
        return self._pairing_text

    @pairing_text.setter
    def pairing_text(self, value: str) -> None:
        if self._pairing_text == value:
            return
        self._pairing_text = value
        self.pairing_text_changed.emit(value)

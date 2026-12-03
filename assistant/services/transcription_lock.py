"""Mutual exclusion between desktop microphone dictation and phone audio-channel dictation."""

from __future__ import annotations


class TranscriptionLock:
    def __init__(self) -> None:
        self.owner: str | None = None

    def acquire(self, owner: str) -> bool:
        if self.owner is not None:
            return False
        self.owner = owner
        return True

    def release(self, owner: str) -> None:
        if self.owner == owner:
            self.owner = None


transcription_lock = TranscriptionLock()

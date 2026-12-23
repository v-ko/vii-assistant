"""Streaming WAV file writer with prefix-scoped rolling retention."""

from __future__ import annotations

import logging
import wave
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2  # Int16 PCM


class WavRecorder:
    """Streams 16 kHz mono Int16 PCM frames to a timestamped WAV file."""

    def __init__(
        self,
        recordings_dir: Path,
        *,
        prefix: str = "recording_",
        max_saved: int = 5,
        sample_rate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        sample_width: int = SAMPLE_WIDTH_BYTES,
    ) -> None:
        self._dir = recordings_dir
        self._prefix = prefix
        self._max_saved = max_saved
        self._sample_rate = sample_rate
        self._channels = channels
        self._sample_width = sample_width
        self._wav: wave.Wave_write | None = None
        self._path: Path | None = None
        self._bytes_written = 0
        self._frame_bytes = channels * sample_width
        self._remainder = b""

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def max_saved(self) -> int:
        return self._max_saved

    @max_saved.setter
    def max_saved(self, value: int) -> None:
        self._max_saved = max(0, int(value))

    def open(self) -> Path | None:
        self.close()
        self._path = None
        self._bytes_written = 0
        self._remainder = b""
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._next_path()
            wf = wave.open(str(path), "wb")
            wf.setnchannels(self._channels)
            wf.setsampwidth(self._sample_width)
            wf.setframerate(self._sample_rate)
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to open recording file: %s", exc)
            return None
        self._wav = wf
        self._path = path
        log.info("Writing recording to %s", path)
        return path

    def write(self, pcm: bytes) -> None:
        if self._wav is None or not pcm:
            return
        buf = self._remainder + pcm if self._remainder else pcm
        usable = len(buf) - (len(buf) % self._frame_bytes)
        self._remainder = buf[usable:]
        if usable == 0:
            return
        try:
            self._wav.writeframes(buf[:usable])
            self._bytes_written += usable
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to write recording file %s: %s", self._path, exc)
            self.close()

    def close(self, *, remove_if_empty: bool = False) -> None:
        if self._wav is None:
            return
        path = self._path
        try:
            self._wav.close()
            if remove_if_empty and self._bytes_written == 0 and path is not None:
                try:
                    path.unlink(missing_ok=True)
                    log.debug("Removed empty recording %s", path)
                except OSError:
                    pass
            else:
                log.info("Saved recording to %s", path)
                self._prune_old()
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to finalize recording %s: %s", path, exc)
        self._wav = None

    def _next_path(self) -> Path:
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        candidate = self._dir / f"{self._prefix}{stamp}.wav"
        counter = 1
        while candidate.exists():
            candidate = self._dir / f"{self._prefix}{stamp}_{counter}.wav"
            counter += 1
        return candidate

    def _prune_old(self) -> None:
        if self._max_saved <= 0:
            return
        existing = sorted(self._dir.glob(f"{self._prefix}*.wav"))
        for old in existing[: -self._max_saved]:
            try:
                old.unlink()
                log.debug("Removed old recording: %s", old.name)
            except OSError as exc:
                log.warning("Failed to remove old recording %s: %s", old.name, exc)

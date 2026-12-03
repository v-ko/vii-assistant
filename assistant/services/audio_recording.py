"""Audio recording service using QAudioSource.

Responsibilities:
- Start/stop recording on toggle
- Accumulate PCM in buffer (16kHz mono int16)
- Update the recording overlay's 10-band spectrum at 10 Hz
- Emit chunk-ready signals for transcription orchestrator
- Stream audio to a WAV file in RECORDINGS_DIR
- Enforce 2h recording cap
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QByteArray, QIODevice, QObject, QTimer, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices

from assistant.actions.recording import set_recording_active
from assistant.constants import MAX_SAVED_RECORDINGS, RECORDINGS_DIR
from assistant.services.spectrum_meter import SPECTRUM_WINDOW_SAMPLES, SpectrumMeter
from assistant.services.wav_recorder import WavRecorder

if TYPE_CHECKING:
    from assistant.components.recording_overlay.view_model import (
        RecordingOverlayViewModel,
    )

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_SIZE_BYTES = 2  # int16
MAX_RECORDING_SECONDS = 7200  # 2 hours hard cap
SPECTRUM_INTERVAL_MS = 100  # 10 Hz


class AudioRecordingService(QObject):
    """Manages audio capture from a configurable input device."""

    # Emitted when a chunk of audio is ready for transcription.
    # Args: (chunk_audio_int16: np.ndarray, chunk_start_time_s: float)
    chunk_ready = Signal(object, float)

    # Emitted after the final partial chunk, if any, has been delivered.
    recording_stopped = Signal()

    def __init__(
        self,
        overlay_view_model: RecordingOverlayViewModel,
        *,
        chunk_duration_s: int,
        overlap_duration_s: int,
        selected_device_id: str = "",
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._overlay_vm = overlay_view_model
        self._chunk_duration_s = chunk_duration_s
        self._overlap_duration_s = overlap_duration_s
        self._selected_device_id = selected_device_id

        self._source: QAudioSource | None = None
        self._io_device: QIODevice | None = None
        self._buffer = QByteArray()
        self._recording = False
        self._start_time: float = 0.0
        self._recorder = WavRecorder(
            RECORDINGS_DIR,
            prefix="recording_",
            max_saved=MAX_SAVED_RECORDINGS,
            sample_rate=SAMPLE_RATE,
            channels=CHANNELS,
            sample_width=SAMPLE_SIZE_BYTES,
        )
        self._recording_path: Path | None = None

        # Spectrum timer (10 Hz while recording)
        self._spectrum_timer = QTimer(self)
        self._spectrum_timer.setInterval(SPECTRUM_INTERVAL_MS)
        self._spectrum_timer.timeout.connect(self._update_spectrum)

        # Cap timer (fires once at max duration)
        self._cap_timer = QTimer(self)
        self._cap_timer.setSingleShot(True)
        self._cap_timer.timeout.connect(self._on_cap_reached)

        # Chunk tracking
        self._next_chunk_sample: int = 0  # sample index for next chunk boundary
        self._chunk_samples: int = chunk_duration_s * SAMPLE_RATE
        self._overlap_samples: int = overlap_duration_s * SAMPLE_RATE

        self._spectrum = SpectrumMeter()

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def recording_path(self) -> Path | None:
        """Path to the current or most recent WAV recording, or None if none opened."""
        return self._recording_path

    @property
    def selected_device_id(self) -> str:
        return self._selected_device_id

    @selected_device_id.setter
    def selected_device_id(self, value: str) -> None:
        self._selected_device_id = value

    @staticmethod
    def available_input_devices() -> list[dict[str, str]]:
        """Return list of available audio input devices as {id, description}."""
        devices = []
        for dev in QMediaDevices.audioInputs():
            devices.append(
                {
                    "id": dev.id().toStdString(),
                    "description": dev.description(),
                }
            )
        return devices

    @property
    def elapsed_seconds(self) -> float:
        if not self._recording:
            return 0.0
        return time.monotonic() - self._start_time

    def toggle(self) -> None:
        if self._recording:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        if self._recording:
            log.warning("Recording already active, ignoring start()")
            return

        # Configure format
        fmt = QAudioFormat()
        fmt.setSampleRate(SAMPLE_RATE)
        fmt.setChannelCount(CHANNELS)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

        # Get input device (selected or default)
        device = None
        if self._selected_device_id:
            for dev in QMediaDevices.audioInputs():
                if dev.id().toStdString() == self._selected_device_id:
                    device = dev
                    break
            if device is None:
                log.warning(
                    "Configured device %r not found, falling back to default",
                    self._selected_device_id,
                )
        if device is None:
            device = QMediaDevices.defaultAudioInput()

        if device.isNull():
            log.error("No audio input device available")
            return

        if not device.isFormatSupported(fmt):
            log.error("Default audio device does not support 16kHz mono Int16")
            return

        self._buffer.clear()
        self._next_chunk_sample = self._chunk_samples
        self._spectrum.reset()
        self._start_time = time.monotonic()

        self._source = QAudioSource(device, fmt, self)
        self._source.setBufferSize(SAMPLE_RATE * SAMPLE_SIZE_BYTES)  # 1s buffer

        self._io_device = self._source.start()
        if self._io_device is None:
            log.error("Failed to start QAudioSource")
            self._source.deleteLater()
            self._source = None
            return

        self._open_wav()
        self._io_device.readyRead.connect(self._on_ready_read)
        self._recording = True
        self._spectrum_timer.start()
        self._cap_timer.start(MAX_RECORDING_SECONDS * 1000)

        set_recording_active(True)
        log.info("Recording started (cap=%ds)", MAX_RECORDING_SECONDS)

    def stop(self) -> None:
        if not self._recording:
            return

        self._recording = False
        self._spectrum_timer.stop()
        self._cap_timer.stop()

        if self._source is not None:
            self._source.stop()
            self._source.deleteLater()
            self._source = None
        self._io_device = None
        self._close_wav()

        # Emit final partial chunk if there's leftover audio
        total_samples = self._buffer.size() // SAMPLE_SIZE_BYTES
        last_emitted = self._next_chunk_sample - self._chunk_samples
        if last_emitted < 0:
            last_emitted = 0
        remaining = total_samples - last_emitted
        if remaining > 0:
            start_sample = max(0, last_emitted - self._overlap_samples)
            start_time = start_sample / SAMPLE_RATE
            chunk_data = self._get_samples(start_sample, total_samples)
            self.chunk_ready.emit(chunk_data, start_time)

        set_recording_active(False)
        self.recording_stopped.emit()
        log.info(
            "Recording stopped (duration=%.1fs, samples=%d)",
            time.monotonic() - self._start_time,
            total_samples,
        )

    def _on_ready_read(self) -> None:
        if self._io_device is None:
            return
        data = self._io_device.readAll()
        if data.isEmpty():
            return
        self._buffer.append(data)
        self._recorder.write(data.data())
        self._check_chunk_boundary()

    def _open_wav(self) -> None:
        self._recording_path = self._recorder.open()

    def _close_wav(self) -> None:
        self._recorder.close()

    def _check_chunk_boundary(self) -> None:
        total_samples = self._buffer.size() // SAMPLE_SIZE_BYTES
        while total_samples >= self._next_chunk_sample:
            # Emit chunk including overlap from previous
            start_sample = max(
                0, self._next_chunk_sample - self._chunk_samples - self._overlap_samples
            )
            end_sample = self._next_chunk_sample
            start_time = start_sample / SAMPLE_RATE
            chunk_data = self._get_samples(start_sample, end_sample)
            log.info(
                "Emitting chunk: start=%.1fs, end=%.1fs, samples=%d",
                start_time,
                end_sample / SAMPLE_RATE,
                len(chunk_data),
            )
            self.chunk_ready.emit(chunk_data, start_time)
            self._next_chunk_sample += self._chunk_samples
            log.debug(
                "Chunk emitted: start=%.1fs, samples=%d",
                start_time,
                len(chunk_data),
            )

    def _get_samples(self, start: int, end: int) -> np.ndarray:
        byte_start = start * SAMPLE_SIZE_BYTES
        byte_end = end * SAMPLE_SIZE_BYTES
        raw = self._buffer.data()[byte_start:byte_end]
        return np.frombuffer(raw, dtype=np.int16).copy()

    def _update_spectrum(self) -> None:
        total_samples = self._buffer.size() // SAMPLE_SIZE_BYTES
        start = max(0, total_samples - SPECTRUM_WINDOW_SAMPLES)
        levels = self._spectrum.levels(self._get_samples(start, total_samples))
        if levels is not None:
            self._overlay_vm.set_bar_levels(levels)

    def _on_cap_reached(self) -> None:
        log.warning("Recording cap reached (%ds), stopping", MAX_RECORDING_SECONDS)
        self.stop()
        # Notify user
        try:
            from subprocess import DEVNULL, Popen

            Popen(
                [
                    "notify-send",
                    "VII Recording",
                    f"Recording stopped: {MAX_RECORDING_SECONDS // 3600}h cap reached",
                ],
                start_new_session=True,
                stdout=DEVNULL,
                stderr=DEVNULL,
            )
        except Exception:
            pass

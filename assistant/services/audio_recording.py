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
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import (
    QByteArray,
    QIODevice,
    QObject,
    Qt,
    QThread,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices, QtAudio

from assistant.actions.recording import set_recording_active, set_recording_arming
from assistant.constants import MAX_SAVED_RECORDINGS, RECORDINGS_DIR
from assistant.services.audio_format import PcmConverter, SampleFormatName
from assistant.services.spectrum_meter import SPECTRUM_WINDOW_SAMPLES, SpectrumMeter
from assistant.services.wav_recorder import WavRecorder
from assistant.utils.notifications import notify_user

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

_QT_TO_FORMAT_NAME: dict[QAudioFormat.SampleFormat, SampleFormatName] = {
    QAudioFormat.SampleFormat.UInt8: "uint8",
    QAudioFormat.SampleFormat.Int16: "int16",
    QAudioFormat.SampleFormat.Int32: "int32",
    QAudioFormat.SampleFormat.Float: "float32",
}


def _candidate_capture_formats(
    device,
) -> list[tuple[QAudioFormat, SampleFormatName]]:
    """Return ordered candidate capture formats for *device*.

    Prefers 16 kHz mono Int16 (zero conversion overhead), then 16 kHz with the
    device's preferred channel/sample format, and finally the device's native
    preferredFormat() (e.g. 48 kHz stereo Float32 on Windows WASAPI / Intel SST).
    """
    candidates: list[tuple[QAudioFormat, SampleFormatName]] = []
    seen: set[tuple[int, int, SampleFormatName]] = set()

    def _add(fmt: QAudioFormat, name: SampleFormatName) -> None:
        key = (fmt.sampleRate(), fmt.channelCount(), name)
        if key not in seen and fmt.sampleRate() > 0 and fmt.channelCount() > 0:
            seen.add(key)
            candidates.append((fmt, name))

    target = QAudioFormat()
    target.setSampleRate(SAMPLE_RATE)
    target.setChannelCount(CHANNELS)
    target.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    if device.isFormatSupported(target):
        _add(target, "int16")

    preferred = device.preferredFormat()
    pref_name = _QT_TO_FORMAT_NAME.get(preferred.sampleFormat())

    if pref_name is not None and preferred.channelCount() > 0:
        hybrid = QAudioFormat(preferred)
        hybrid.setSampleRate(SAMPLE_RATE)
        if device.isFormatSupported(hybrid):
            _add(hybrid, pref_name)
        _add(preferred, pref_name)

    return candidates


class _AudioCaptureWorker(QObject):
    """Owns QAudioSource on a dedicated QThread so mic setup never blocks the UI."""

    pcm_ready = Signal(int, bytes)
    capture_failed = Signal(int, str)

    def __init__(self, active_session_fn: Callable[[], int]) -> None:
        super().__init__()
        self._active_session_fn = active_session_fn
        self._source: QAudioSource | None = None
        self._io_device: QIODevice | None = None
        self._converter: PcmConverter | None = None
        self._session_id: int = 0

    @Slot()
    def warmup(self) -> None:
        """Pre-load QtMultimedia backend plugins before the first recording."""
        try:
            device = QMediaDevices.defaultAudioInput()
            if not device.isNull():
                _candidate_capture_formats(device)
        except Exception:
            log.debug("Audio backend warmup failed", exc_info=True)

    @Slot(int, str)
    def start_capture(self, session_id: int, selected_device_id: str) -> None:
        if session_id != self._active_session_fn():
            return

        self._teardown_source()

        device = None
        if selected_device_id:
            for dev in QMediaDevices.audioInputs():
                if dev.id().toStdString() == selected_device_id:
                    device = dev
                    break
            if device is None:
                log.warning(
                    "Configured device %r not found, falling back to default",
                    selected_device_id,
                )
        if device is None:
            device = QMediaDevices.defaultAudioInput()

        if device.isNull():
            self.capture_failed.emit(
                session_id,
                "No microphone detected. Connect an audio input device and "
                "check Settings → Transcription.",
            )
            return

        candidates = _candidate_capture_formats(device)
        if not candidates:
            self.capture_failed.emit(
                session_id,
                f"Microphone '{device.description()}' does not expose a supported "
                "audio format. Try selecting another input device in Settings.",
            )
            return

        # Try opening QAudioSource with each candidate format in order.
        # On Windows WASAPI (e.g. Intel SST), isFormatSupported(16 kHz Int16)
        # can return True while start() still fails until opened at preferredFormat().
        last_err = QtAudio.Error.NoError
        opened_source: QAudioSource | None = None
        opened_io: QIODevice | None = None
        opened_fmt: QAudioFormat | None = None
        opened_name: SampleFormatName | None = None

        for fmt, fmt_name in candidates:
            if session_id != self._active_session_fn():
                return
            source = QAudioSource(device, fmt, self)
            io_dev = source.start()
            if session_id != self._active_session_fn():
                source.stop()
                source.deleteLater()
                return
            err = source.error()
            if io_dev is not None and err == QtAudio.Error.NoError:
                opened_source = source
                opened_io = io_dev
                opened_fmt = fmt
                opened_name = fmt_name
                break
            last_err = err
            log.warning(
                "QAudioSource.start() failed for '%s' at %d Hz %dch %s (%s); trying next format",
                device.description(),
                fmt.sampleRate(),
                fmt.channelCount(),
                fmt_name,
                err.name if hasattr(err, "name") else err,
            )
            source.stop()
            source.deleteLater()

        if (
            opened_source is None
            or opened_io is None
            or opened_fmt is None
            or opened_name is None
        ):
            self.capture_failed.emit(
                session_id,
                f"Could not start microphone '{device.description()}' "
                f"({last_err.name if hasattr(last_err, 'name') else last_err}). "
                "Check microphone privacy settings or try another device in Settings.",
            )
            return

        converter = PcmConverter(
            source_rate=opened_fmt.sampleRate(),
            channels=opened_fmt.channelCount(),
            sample_format=opened_name,
            target_rate=SAMPLE_RATE,
        )
        if not converter.is_passthrough:
            log.info(
                "Capturing from '%s' at %d Hz %dch %s (resampling to %d Hz mono int16)",
                device.description(),
                opened_fmt.sampleRate(),
                opened_fmt.channelCount(),
                opened_name,
                SAMPLE_RATE,
            )

        self._session_id = session_id
        self._source = opened_source
        self._io_device = opened_io
        self._converter = converter
        self._source.stateChanged.connect(self._on_audio_state_changed)
        self._io_device.readyRead.connect(self._on_ready_read)

    @Slot()
    def stop_capture(self) -> None:
        self._teardown_source()

    @Slot()
    def shutdown(self) -> None:
        self._teardown_source()
        QThread.currentThread().quit()

    def _teardown_source(self) -> None:
        self._session_id = 0
        if self._io_device is not None:
            try:
                self._io_device.readyRead.disconnect(self._on_ready_read)
            except (RuntimeError, TypeError):
                pass
        if self._source is not None:
            try:
                self._source.stateChanged.disconnect(self._on_audio_state_changed)
            except (RuntimeError, TypeError):
                pass
            self._source.stop()
            self._source.deleteLater()
            self._source = None
        self._io_device = None
        self._converter = None

    def _on_ready_read(self) -> None:
        if self._io_device is None or self._session_id == 0:
            return
        data = self._io_device.readAll()
        if data.isEmpty():
            return
        raw = bytes(data.data())
        if self._converter is not None:
            raw = self._converter.convert(raw)
        if not raw or self._session_id != self._active_session_fn():
            return
        self.pcm_ready.emit(self._session_id, raw)

    def _on_audio_state_changed(self) -> None:
        if self._source is None or self._session_id == 0:
            return
        err = self._source.error()
        if err not in (QtAudio.Error.NoError, QtAudio.Error.UnderrunError):
            sid = self._session_id
            msg = (
                f"Microphone stream interrupted ({err.name if hasattr(err, 'name') else err}). "
                "Recording stopped."
            )
            self._teardown_source()
            self.capture_failed.emit(sid, msg)


class AudioRecordingService(QObject):
    """Manages audio capture from a configurable input device."""

    # Emitted when a chunk of audio is ready for transcription.
    # Args: (chunk_audio_int16: np.ndarray, chunk_start_time_s: float)
    chunk_ready = Signal(object, float)

    # Emitted after the final partial chunk, if any, has been delivered.
    recording_stopped = Signal()

    # Emitted when recording cannot start or encounters a hardware/stream error.
    recording_error = Signal(str)

    # Internal queued signals to the audio capture worker thread
    _req_warmup = Signal()
    _req_start = Signal(int, str)
    _req_stop = Signal()
    _req_shutdown = Signal()

    def __init__(
        self,
        overlay_view_model: RecordingOverlayViewModel,
        *,
        chunk_duration_s: int,
        overlap_duration_s: int,
        selected_device_id: str = "",
        max_saved_recordings: int = MAX_SAVED_RECORDINGS,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._overlay_vm = overlay_view_model
        self._chunk_duration_s = chunk_duration_s
        self._overlap_duration_s = overlap_duration_s
        self._selected_device_id = selected_device_id

        self._buffer = QByteArray()
        self._recording = False
        self._armed = False
        self._session_id: int = 0
        self._start_time: float = 0.0
        self._recorder = WavRecorder(
            RECORDINGS_DIR,
            prefix="recording_",
            max_saved=max_saved_recordings,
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

        # Dedicated thread for QtMultimedia device setup and audio capture
        self._capture_thread = QThread(self)
        self._worker = _AudioCaptureWorker(lambda: self._session_id)
        self._worker.moveToThread(self._capture_thread)
        self._req_warmup.connect(
            self._worker.warmup, Qt.ConnectionType.QueuedConnection
        )
        self._req_start.connect(
            self._worker.start_capture, Qt.ConnectionType.QueuedConnection
        )
        self._req_stop.connect(
            self._worker.stop_capture, Qt.ConnectionType.QueuedConnection
        )
        self._req_shutdown.connect(
            self._worker.shutdown, Qt.ConnectionType.QueuedConnection
        )
        self._worker.pcm_ready.connect(
            self._on_pcm_ready, Qt.ConnectionType.QueuedConnection
        )
        self._worker.capture_failed.connect(
            self._on_capture_failed, Qt.ConnectionType.QueuedConnection
        )
        self._capture_thread.finished.connect(self._worker.deleteLater)
        self._capture_thread.start()

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_armed(self) -> bool:
        """True once the microphone has delivered its first audio samples."""
        return self._armed

    @property
    def max_saved_recordings(self) -> int:
        return self._recorder.max_saved

    @max_saved_recordings.setter
    def max_saved_recordings(self, value: int) -> None:
        self._recorder.max_saved = value

    def warmup(self) -> None:
        """Pre-load the audio backend on the capture thread."""
        if self._capture_thread.isRunning():
            self._req_warmup.emit()

    def shutdown(self) -> None:
        """Stop any active capture and cleanly exit the capture worker thread."""
        self._session_id += 1
        self._recording = False
        self._armed = False
        self._spectrum_timer.stop()
        self._cap_timer.stop()
        if self._capture_thread.isRunning():
            self._req_shutdown.emit()
            if not self._capture_thread.wait(2000):
                self._capture_thread.quit()
                self._capture_thread.wait(1000)

    def _fail(self, message: str) -> None:
        log.error("%s", message)
        self.recording_error.emit(message)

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
        if not self._recording or not self._armed:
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

        self._buffer.clear()
        self._next_chunk_sample = self._chunk_samples
        self._spectrum.reset()
        self._start_time = time.monotonic()
        self._recording = True
        self._armed = False
        self._session_id += 1

        set_recording_arming(True)
        self._req_start.emit(self._session_id, self._selected_device_id)
        log.info("Recording arming (session=%d)", self._session_id)

    def stop(self) -> None:
        if not self._recording:
            return

        was_armed = self._armed
        self._recording = False
        self._armed = False
        self._session_id += 1
        self._spectrum_timer.stop()
        self._cap_timer.stop()
        self._req_stop.emit()

        if was_armed:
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

        set_recording_arming(False)
        set_recording_active(False)
        self.recording_stopped.emit()
        if was_armed:
            log.info(
                "Recording stopped (duration=%.1fs, samples=%d)",
                time.monotonic() - self._start_time,
                total_samples,
            )
        else:
            log.info("Recording cancelled while arming")

    @Slot(int, bytes)
    def _on_pcm_ready(self, session_id: int, raw: bytes) -> None:
        if not self._recording or session_id != self._session_id or not raw:
            return
        if not self._armed:
            self._armed = True
            self._start_time = time.monotonic()
            self._open_wav()
            self._spectrum_timer.start()
            self._cap_timer.start(MAX_RECORDING_SECONDS * 1000)
            set_recording_active(True)
            log.info("Recording started (cap=%ds)", MAX_RECORDING_SECONDS)
        self._buffer.append(raw)
        self._recorder.write(raw)
        self._check_chunk_boundary()

    @Slot(int, str)
    def _on_capture_failed(self, session_id: int, message: str) -> None:
        if not self._recording or session_id != self._session_id:
            return
        self.stop()
        self._fail(message)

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
        notify_user(
            "VII Recording",
            f"Recording stopped: {MAX_RECORDING_SECONDS // 3600}h cap reached",
            level="warning",
        )

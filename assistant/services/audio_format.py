"""Streaming PCM conversion and resampling to 16 kHz mono Int16.

Allows AudioRecordingService to capture at whatever native format a device
exposes (e.g. 48 kHz stereo Float32 on Windows WASAPI) while feeding uniform
16 kHz mono Int16 PCM downstream to WavRecorder, SpectrumMeter, and ASR.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

SampleFormatName = Literal["uint8", "int16", "int32", "float32"]

_BYTES_PER_SAMPLE: dict[SampleFormatName, int] = {
    "uint8": 1,
    "int16": 2,
    "int32": 4,
    "float32": 4,
}


class PcmConverter:
    """Stateful streaming converter to target_rate Hz mono Int16 PCM."""

    def __init__(
        self,
        *,
        source_rate: int,
        channels: int,
        sample_format: SampleFormatName,
        target_rate: int = 16000,
    ) -> None:
        if source_rate <= 0:
            raise ValueError(f"Invalid source_rate: {source_rate}")
        if channels <= 0:
            raise ValueError(f"Invalid channel count: {channels}")
        if sample_format not in _BYTES_PER_SAMPLE:
            raise ValueError(f"Unsupported sample_format: {sample_format!r}")
        if target_rate <= 0:
            raise ValueError(f"Invalid target_rate: {target_rate}")

        self.source_rate = source_rate
        self.channels = channels
        self.sample_format = sample_format
        self.target_rate = target_rate

        self._frame_bytes = _BYTES_PER_SAMPLE[sample_format] * channels
        self._is_passthrough = (
            source_rate == target_rate and channels == 1 and sample_format == "int16"
        )
        self._remainder = b""

        # Continuous resampling state across chunks
        self._step = source_rate / target_rate
        self._next_src_pos = 0.0
        self._prev_sample: float | None = None

    @property
    def is_passthrough(self) -> bool:
        return self._is_passthrough

    def reset(self) -> None:
        self._remainder = b""
        self._next_src_pos = 0.0
        self._prev_sample = None

    def convert(self, data: bytes) -> bytes:
        """Convert raw interleaved input PCM bytes to target_rate mono Int16 bytes."""
        if not data:
            return b""

        buf = self._remainder + data
        usable = (len(buf) // self._frame_bytes) * self._frame_bytes
        self._remainder = buf[usable:]
        if usable == 0:
            return b""
        aligned = buf[:usable]

        if self._is_passthrough:
            return aligned

        mono = self._decode_to_mono_float32(aligned)
        if mono.size == 0:
            return b""

        if self.source_rate != self.target_rate:
            mono = self._resample(mono)
            if mono.size == 0:
                return b""

        clipped = np.clip(mono, -1.0, 1.0)
        int16 = np.rint(clipped * 32767.0).astype("<i2")
        return int16.tobytes()

    def _decode_to_mono_float32(self, raw: bytes) -> np.ndarray:
        if self.sample_format == "int16":
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif self.sample_format == "int32":
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif self.sample_format == "float32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
        elif self.sample_format == "uint8":
            arr = (
                np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
            ) / 128.0
        else:  # pragma: no cover
            raise ValueError(f"Unsupported sample_format: {self.sample_format!r}")

        if self.channels > 1:
            arr = arr.reshape(-1, self.channels).mean(axis=1)
        return arr

    def _resample(self, mono: np.ndarray) -> np.ndarray:
        """Linear-interpolated streaming resampler with continuous phase tracking."""
        n = mono.size
        if n == 0:
            return mono

        # Prepend the last sample of the previous chunk so positions in (-1, 0)
        # can interpolate smoothly across chunk boundaries.
        if self._prev_sample is not None:
            extended = np.empty(n + 1, dtype=np.float32)
            extended[0] = self._prev_sample
            extended[1:] = mono
            offset = 1.0
        else:
            extended = mono
            offset = 0.0

        # When downsampling significantly (e.g. 48k -> 16k), apply a simple
        # box prefilter of width floor(step) to suppress high-frequency aliasing.
        if self._step >= 2.0 and extended.size >= int(self._step):
            win = int(self._step)
            kernel = np.full(win, 1.0 / win, dtype=np.float32)
            filtered = np.convolve(extended, kernel, mode="same")
        else:
            filtered = extended

        max_pos = n - 1.0
        if self._next_src_pos > max_pos:
            self._next_src_pos -= n
            self._prev_sample = float(mono[-1])
            return np.empty(0, dtype=np.float32)

        count = int(np.floor((max_pos - self._next_src_pos) / self._step)) + 1
        positions = self._next_src_pos + np.arange(count, dtype=np.float64) * self._step
        idx = positions + offset
        lo = np.floor(idx).astype(np.int64)
        hi = np.minimum(lo + 1, filtered.size - 1)
        frac = (idx - lo).astype(np.float32)
        out = filtered[lo] * (1.0 - frac) + filtered[hi] * frac

        self._next_src_pos = float(positions[-1] + self._step - n)
        self._prev_sample = float(mono[-1])
        return out

"""The recording overlay's voice spectrum bars, from 16 kHz mono int16 audio."""

from __future__ import annotations

import numpy as np

SPECTRUM_WINDOW_SAMPLES = 800  # 50 ms at 16 kHz
SPECTRUM_STEP_SAMPLES = 1600  # 100 ms (~10 Hz) cadence for streaming PCM
NUM_BANDS = 10


class SpectrumMeter:
    """Computes 10 log-spaced voice band levels (0..1) from 16 kHz mono int16 audio."""

    def __init__(self) -> None:
        self._peak: float = 1.0
        self._warmup: int = 0
        self._stream_buf = np.empty(0, dtype=np.int16)
        self._since_emit: int = 0
        self._trailing_byte: bytes = b""

    def reset(self) -> None:
        self._peak = 1.0
        self._warmup = 0
        self._stream_buf = np.empty(0, dtype=np.int16)
        self._since_emit = 0
        self._trailing_byte = b""

    def feed_pcm(self, pcm: bytes) -> list[float] | None:
        """Feed arbitrary-sized 16 kHz mono little-endian int16 PCM frames.

        Returns updated bar levels at ~10 Hz (every 1600 samples, using the latest
        800-sample / 50 ms window) so any frame size (e.g. 40 ms AudioWorklet
        frames) drives the meter at its calibrated 10 Hz decay cadence.
        """
        if not pcm:
            return None
        data = self._trailing_byte + pcm
        rem = len(data) % 2
        if rem:
            self._trailing_byte = data[-rem:]
            data = data[:-rem]
        else:
            self._trailing_byte = b""
        if not data:
            return None

        incoming = np.frombuffer(data, dtype="<i2")
        self._stream_buf = np.concatenate([self._stream_buf, incoming])
        if len(self._stream_buf) > SPECTRUM_WINDOW_SAMPLES:
            self._stream_buf = self._stream_buf[-SPECTRUM_WINDOW_SAMPLES:]
        self._since_emit += len(incoming)

        if self._since_emit < SPECTRUM_STEP_SAMPLES:
            return None
        self._since_emit %= SPECTRUM_STEP_SAMPLES
        return self.levels(self._stream_buf)

    def levels(self, samples: np.ndarray) -> list[float] | None:
        """Compute bar levels over the trailing 50 ms. Returns None during 300 ms warmup."""
        if len(samples) < SPECTRUM_WINDOW_SAMPLES:
            return [0.0] * NUM_BANDS

        windowed_samples = samples[-SPECTRUM_WINDOW_SAMPLES:].astype(np.float32)

        # Noise gate: if RMS is below threshold, show flat bars
        rms = float(np.sqrt(np.mean(windowed_samples * windowed_samples)))
        if rms < 300.0:
            return [0.0] * NUM_BANDS

        # Apply Hann window and FFT
        window = np.hanning(len(windowed_samples))
        spectrum = np.abs(np.fft.rfft(windowed_samples * window))

        # Focus on voice frequencies: 100 Hz - 4000 Hz (at 16 kHz / 800-pt FFT: 20 Hz/bin)
        voice_spectrum = spectrum[5:200]

        n_bins = len(voice_spectrum)
        levels: list[float] = []
        for i in range(NUM_BANDS):
            frac_lo = (np.exp(i / NUM_BANDS * np.log(n_bins + 1)) - 1) / n_bins
            frac_hi = (np.exp((i + 1) / NUM_BANDS * np.log(n_bins + 1)) - 1) / n_bins
            b_lo = int(frac_lo * n_bins)
            b_hi = max(b_lo + 1, int(frac_hi * n_bins))
            levels.append(float(np.mean(voice_spectrum[b_lo:b_hi])))

        # Normalize with fast-adapting peak (instant attack, ~1.5 s half-life at 10 Hz)
        current_peak = max(levels) if levels else 1.0
        if current_peak > self._peak:
            self._peak = current_peak
        else:
            self._peak *= 0.96

        effective_peak = max(self._peak, 1.0)
        levels = [min(1.0, v / effective_peak) for v in levels]

        # Warmup: suppress display for first 300 ms to let peak stabilize
        if self._warmup < 3:
            self._warmup += 1
            return None

        return levels

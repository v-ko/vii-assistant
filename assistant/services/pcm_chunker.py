"""Cuts a stream of 16 kHz mono 16-bit PCM into overlapping chunks for Parakeet ASR."""

from __future__ import annotations

import numpy as np

from assistant.services.transcription_chunking import (
    CHUNK_DURATION_S,
    OVERLAP_DURATION_S,
)

SAMPLE_RATE = 16000


class PcmChunker:
    """Cuts arriving 16 kHz mono Int16 PCM bytes into chunks matching AudioRecordingService.

    Each emitted chunk ends `CHUNK_DURATION_S` after the previous chunk's end and starts
    `OVERLAP_DURATION_S` before that end so `stitch_chunk_results` can align words across
    boundaries. `flush()` emits any remaining tail samples at the end of an utterance.
    """

    def __init__(
        self,
        *,
        chunk_duration_s: float = CHUNK_DURATION_S,
        overlap_duration_s: float = OVERLAP_DURATION_S,
    ) -> None:
        self._chunk = int(chunk_duration_s * SAMPLE_RATE)
        self._overlap = int(overlap_duration_s * SAMPLE_RATE)
        self._kept = np.empty(0, dtype=np.int16)
        self._kept_from = 0
        self._last_end = 0
        self._trailing_byte = b""

    def feed(self, pcm: bytes) -> list[tuple[np.ndarray, float]]:
        if not pcm:
            return []
        data = self._trailing_byte + pcm
        rem = len(data) % 2
        if rem:
            self._trailing_byte = data[-rem:]
            data = data[:-rem]
        else:
            self._trailing_byte = b""
        if not data:
            return []

        samples = np.frombuffer(data, dtype="<i2")
        self._kept = np.concatenate([self._kept, samples])
        chunks: list[tuple[np.ndarray, float]] = []
        while self._end() >= self._last_end + self._chunk:
            chunks.append(self._cut(self._last_end + self._chunk))
        return chunks

    def flush(self) -> tuple[np.ndarray, float] | None:
        if self._end() <= self._last_end:
            return None
        return self._cut(self._end())

    def _end(self) -> int:
        return self._kept_from + len(self._kept)

    def _cut(self, end: int) -> tuple[np.ndarray, float]:
        start = max(0, self._last_end - self._overlap)
        chunk = self._kept[start - self._kept_from : end - self._kept_from].copy()
        self._last_end = end
        drop = max(0, end - self._overlap) - self._kept_from
        self._kept, self._kept_from = self._kept[drop:], self._kept_from + drop
        return chunk, start / SAMPLE_RATE

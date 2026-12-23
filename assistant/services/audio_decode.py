"""Decode uploaded audio containers (WebM/Opus, MP4/AAC, Ogg, WAV) to 16 kHz mono Int16 PCM."""

from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000


def decode_audio_to_pcm16(
    path: Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> bytes:
    """Decode an audio file into 16 kHz mono little-endian Int16 PCM bytes.

    Tries PyAV (`av`) in-process first for fast, dependency-bundled decoding across
    WebM/Opus, MP4/AAC, Ogg, and WAV on Linux & Windows. Falls back to stdlib `wave`
    for simple WAV inputs and finally the `ffmpeg` CLI if available.
    """
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError("Audio file is empty")

    errors: list[str] = []

    pcm = _decode_with_pyav(path, sample_rate, errors)
    if pcm is None:
        pcm = _decode_with_wave(path, sample_rate, errors)
    if pcm is None:
        pcm = _decode_with_ffmpeg(path, sample_rate, errors)

    if pcm is None:
        detail = "; ".join(errors) if errors else "no audio decoder available"
        raise ValueError(f"Could not decode audio file {path.name}: {detail}")
    if len(pcm) < 2:
        raise ValueError("Decoded audio contains no samples")
    return pcm


def _decode_with_pyav(path: Path, sample_rate: int, errors: list[str]) -> bytes | None:
    try:
        import av  # type: ignore[import-untyped]
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pyav unavailable: {exc}")
        return None

    try:
        chunks: list[bytes] = []
        with av.open(str(path)) as container:
            if not container.streams.audio:
                errors.append("pyav: file has no audio stream")
                return None
            resampler = av.AudioResampler(
                format="s16",
                layout="mono",
                rate=sample_rate,
            )
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(np.ascontiguousarray(arr, dtype="<i2").tobytes())
            # Flush any buffered resampler tail samples.
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(np.ascontiguousarray(arr, dtype="<i2").tobytes())
        return b"".join(chunks)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pyav: {exc}")
        return None


def _decode_with_wave(path: Path, sample_rate: int, errors: list[str]) -> bytes | None:
    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            src_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except Exception as exc:  # noqa: BLE001
        errors.append(f"wave: {exc}")
        return None

    if sampwidth != 2 or channels < 1 or src_rate <= 0:
        errors.append(
            f"wave: unsupported format (ch={channels}, width={sampwidth}, rate={src_rate})"
        )
        return None
    if not frames:
        return b""

    samples = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
        samples = np.clip(np.round(samples), -32768, 32767).astype("<i2")
    if src_rate != sample_rate and len(samples) > 0:
        out_len = max(1, int(round(len(samples) * sample_rate / src_rate)))
        src_x = np.linspace(0.0, len(samples) - 1, num=len(samples), dtype=np.float64)
        dst_x = np.linspace(0.0, len(samples) - 1, num=out_len, dtype=np.float64)
        resampled = np.interp(dst_x, src_x, samples.astype(np.float64))
        samples = np.clip(np.round(resampled), -32768, 32767).astype("<i2")
    return samples.tobytes()


def _decode_with_ffmpeg(
    path: Path, sample_rate: int, errors: list[str]
) -> bytes | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        errors.append("ffmpeg: not found on PATH")
        return None
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "pipe:1",
            ],
            capture_output=True,
            check=False,
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ffmpeg: {exc}")
        return None
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        errors.append(f"ffmpeg exited {proc.returncode}: {stderr or 'unknown error'}")
        return None
    return proc.stdout

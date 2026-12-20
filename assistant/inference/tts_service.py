"""Kokoro-82M text-to-speech service via ONNX Runtime + espeak-ng.

Mirrors `ParakeetTranscriber`: runs pre-exported ONNX weights directly on
`onnxruntime` (CUDA when available, CPU fallback) with zero PyTorch/spacy
dependencies so it works natively on modern Python (3.13/3.14+).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from assistant.paths import CACHE_DIR

log = logging.getLogger(__name__)

KOKORO_SAMPLE_RATE = 24000
KOKORO_ONNX_REPO_ID = "onnx-community/Kokoro-82M-v1.0-ONNX"
KOKORO_DEFAULT_MODEL_FILE = "onnx/model.onnx"
KOKORO_DEFAULT_CACHE_DIR = CACHE_DIR / "models" / "kokoro-82m-v1.0-onnx"
DEFAULT_VOICE = "alba"
DEFAULT_LANG_CODE = "a"
DEFAULT_TTS_BACKEND = "pocket"
MAX_TTS_CHARS = 4000
MAX_PENDING_TTS_JOBS = 4
MAX_PHONEME_TOKENS = 450  # Kokoro hard ceiling is 510 phoneme tokens per pass
ESPEAK_LANG_MAP: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}
VALID_LANG_CODES = frozenset(ESPEAK_LANG_MAP.keys())
# Strictly allow only safe catalog-style voice IDs (e.g. `alba`, `af_heart`, `bm_george`)
# so user input can never escape the voices directory or fetch arbitrary paths.
VOICE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")

# Misaki's exact espeak-ng IPA -> Kokoro phoneme symbol substitutions.
_EN_ESPEAK_TO_KOKORO: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "ʔˌn\u0329": "ʔn",
            "ʔn\u0329": "ʔn",
            "a^ɪ": "I",
            "a^ʊ": "W",
            "d^ʒ": "ʤ",
            "e^ɪ": "A",
            "e": "A",
            "t^ʃ": "ʧ",
            "ɔ^ɪ": "Y",
            "ə^l": "ᵊl",
            "ʲo": "jo",
            "ʲə": "jə",
            "ʲ": "",
            "ɚ": "əɹ",
            "r": "ɹ",
            "x": "k",
            "ç": "k",
            "ɐ": "ə",
            "ɬ": "l",
            "\u0303": "",
        }.items(),
        key=lambda kv: -len(kv[0]),
    )
)

_GENERIC_ESPEAK_TO_KOKORO: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "a^ɪ": "I",
            "a^ʊ": "W",
            "d^z": "ʣ",
            "d^ʒ": "ʤ",
            "e^ɪ": "A",
            "o^ʊ": "O",
            "ə^ʊ": "Q",
            "s^s": "S",
            "t^s": "ʦ",
            "t^ʃ": "ʧ",
            "ɔ^ɪ": "Y",
        }.items(),
        key=lambda kv: -len(kv[0]),
    )
)

# Split punctuation followed by whitespace/end (preserves decimals like `3.14`).
_PUNCT_SPLIT_RE = re.compile(r"([,.;:!?]+(?=\s|$)|[—…]+)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"\S+")


class TtsBusyError(RuntimeError):
    """Raised when the bounded TTS synthesis queue is full."""


@dataclass(frozen=True, slots=True)
class TtsWordTiming:
    word: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class TtsChunk:
    index: int
    text: str
    pcm16: bytes
    sample_rate: int
    duration_ms: int
    offset_ms: int
    words: list[TtsWordTiming]


@dataclass(frozen=True, slots=True)
class TtsResult:
    pcm16: bytes
    sample_rate: int
    duration_ms: int
    words: list[TtsWordTiming]


class TtsBackend(Protocol):
    def synthesize(
        self,
        text: str,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> TtsResult: ...


def espeak_ipa_to_kokoro(ipa: str, *, lang_code: str = DEFAULT_LANG_CODE) -> str:
    """Convert raw `espeak-ng --ipa --tie=^` output into Kokoro's phoneme alphabet."""
    ps = ipa.strip()
    if lang_code in ("a", "b"):
        for old, new in _EN_ESPEAK_TO_KOKORO:
            ps = ps.replace(old, new)
        ps = re.sub(r"(\S)\u0329", r"ᵊ\1", ps).replace(chr(809), "")
        if lang_code == "b":
            ps = ps.replace("e^ə", "ɛː").replace("iə", "ɪə").replace("ə^ʊ", "Q")
        else:
            ps = (
                ps.replace("o^ʊ", "O")
                .replace("ɜːɹ", "ɜɹ")
                .replace("ɜː", "ɜɹ")
                .replace("ɪə", "iə")
                .replace("ː", "")
            )
        ps = ps.replace("o", "ɔ").replace("ɾ", "T").replace("ʔ", "t").replace("^", "")
        return ps

    for old, new in _GENERIC_ESPEAK_TO_KOKORO:
        ps = ps.replace(old, new)
    return ps.replace("^", "").replace("-", "")


def split_text_chunks(text: str, *, max_chars: int = 280) -> list[str]:
    """Split text into sentence-sized chunks so each ONNX pass stays under 510 phonemes."""
    raw_sentences = [
        s.strip() for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()
    ]
    chunks: list[str] = []
    for sentence in raw_sentences:
        if len(sentence) <= max_chars:
            chunks.append(sentence)
            continue
        words = sentence.split()
        buf: list[str] = []
        buf_len = 0
        for w in words:
            added = len(w) + (1 if buf else 0)
            if buf and buf_len + added > max_chars:
                chunks.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += added
        if buf:
            chunks.append(" ".join(buf))
    return chunks


def estimate_chunk_word_timings(
    chunk_text: str, *, offset_ms: int, duration_ms: int
) -> list[TtsWordTiming]:
    """Distribute a chunk's measured duration across its spoken words by weight."""
    raw_words: list[str] = []
    for match in _WORD_RE.finditer(chunk_text):
        token = match.group(0).strip(".,;:!?\"'()[]{}—…")
        if token and any(c.isalnum() for c in token):
            raw_words.append(token)
    if not raw_words or duration_ms <= 0:
        return []

    weights = [max(1, len(w)) for w in raw_words]
    total_weight = float(sum(weights))
    timings: list[TtsWordTiming] = []
    acc = 0.0
    for word, weight in zip(raw_words, weights):
        start_ms = offset_ms + int(round((acc / total_weight) * duration_ms))
        acc += weight
        end_ms = offset_ms + int(round((acc / total_weight) * duration_ms))
        timings.append(
            TtsWordTiming(word=word, start_ms=start_ms, end_ms=max(start_ms, end_ms))
        )
    return timings


def _run_espeak_lines(
    segments: list[str], *, espeak_voice: str, espeak_bin: str
) -> list[str]:
    """Phonemize text segments via `espeak-ng`, batching in one process when safe."""
    if not segments:
        return []
    cmd = [espeak_bin, "-v", espeak_voice, "-q", "--ipa", "--tie=^"]
    win_kwargs: dict[str, Any] = (
        {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
        if sys.platform == "win32"
        else {}
    )
    proc = subprocess.run(
        cmd,
        input="\n".join(segments) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
        **win_kwargs,
    )
    lines = proc.stdout.splitlines()
    if len(lines) == len(segments):
        return lines

    # Fallback if espeak wrapped any segment onto multiple lines.
    out: list[str] = []
    for seg in segments:
        single = subprocess.run(
            cmd + [seg],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
            **win_kwargs,
        )
        out.append(
            " ".join(ln.strip() for ln in single.stdout.splitlines() if ln.strip())
        )
    return out


def phonemize_for_kokoro(
    text: str,
    *,
    lang_code: str = DEFAULT_LANG_CODE,
    espeak_bin: str = "espeak-ng",
) -> str:
    """Convert text into Kokoro phonemes while preserving sentence punctuation."""
    espeak_voice = ESPEAK_LANG_MAP[lang_code]
    parts = _PUNCT_SPLIT_RE.split(text.strip())
    seg_indices: list[int] = []
    segments: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 0 and part.strip():
            seg_indices.append(idx)
            segments.append(part.strip())

    raw_ipas = _run_espeak_lines(
        segments, espeak_voice=espeak_voice, espeak_bin=espeak_bin
    )
    ipa_by_idx = {
        idx: espeak_ipa_to_kokoro(ipa, lang_code=lang_code)
        for idx, ipa in zip(seg_indices, raw_ipas)
    }

    rebuilt: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 0:
            phonemes = ipa_by_idx.get(idx, "")
            if phonemes:
                if rebuilt and not rebuilt[-1].endswith(" "):
                    rebuilt.append(" ")
                rebuilt.append(phonemes)
        elif part:
            rebuilt.append(part)
    return "".join(rebuilt).strip()


def _detect_ort_providers(device: str | None) -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    want_cuda = device == "cuda" or (
        device is None and "CUDAExecutionProvider" in available
    )
    if want_cuda and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class KokoroOnnxTtsBackend:
    """Lazy Kokoro-82M ONNX Runtime backend (mirrors ParakeetTranscriber)."""

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        repo_id: str = KOKORO_ONNX_REPO_ID,
        model_file: str | None = None,
        device: str | None = None,
        espeak_bin: str | None = None,
    ) -> None:
        env_dir = os.environ.get("VII_KOKORO_MODEL_DIR")
        self._model_dir = Path(model_dir or env_dir or KOKORO_DEFAULT_CACHE_DIR)
        self._repo_id = repo_id
        self._model_file = (
            model_file
            or os.environ.get("VII_KOKORO_MODEL_FILE")
            or KOKORO_DEFAULT_MODEL_FILE
        )
        self._device = device or os.environ.get("VII_KOKORO_DEVICE") or None
        self._espeak_bin = espeak_bin or shutil.which("espeak-ng") or "espeak-ng"
        self._session: Any = None
        self._vocab: dict[str, int] | None = None
        self._voices: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _resolve_asset(self, rel_path: str) -> Path:
        local = self._model_dir / rel_path
        if local.is_file():
            return local
        flat = self._model_dir / Path(rel_path).name
        if flat.is_file():
            return flat
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "Kokoro ONNX model not found locally and `huggingface_hub` is not installed"
            ) from exc
        return Path(hf_hub_download(self._repo_id, rel_path))

    def _ensure_loaded(self) -> tuple[Any, dict[str, int]]:
        if self._session is not None and self._vocab is not None:
            return self._session, self._vocab
        if shutil.which(self._espeak_bin) is None:
            raise RuntimeError(
                "espeak-ng binary is required for Kokoro ONNX TTS (install `espeak-ng`)"
            )
        import onnxruntime as ort

        model_path = self._resolve_asset(self._model_file)
        tok_path = self._resolve_asset("tokenizer.json")
        with tok_path.open("r", encoding="utf-8") as fp:
            vocab = json.load(fp)["model"]["vocab"]

        providers = _detect_ort_providers(self._device)
        log.info(
            "Loading Kokoro ONNX model=%s providers=%s",
            model_path,
            providers,
        )
        try:
            self._session = ort.InferenceSession(str(model_path), providers=providers)
        except Exception as exc:  # noqa: BLE001
            if "CUDAExecutionProvider" not in providers:
                raise
            log.warning(
                "Kokoro CUDAExecutionProvider init failed (%s); falling back to CPUExecutionProvider",
                exc,
            )
            self._session = ort.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        self._vocab = {str(k): int(v) for k, v in vocab.items()}
        return self._session, self._vocab

    def _load_voice(self, voice: str) -> np.ndarray:
        cached = self._voices.get(voice)
        if cached is not None:
            return cached
        voice_path = self._resolve_asset(f"voices/{voice}.bin")
        arr = np.fromfile(voice_path, dtype=np.float32).reshape(-1, 1, 256)
        if arr.shape[0] == 0:
            raise RuntimeError(f"Empty Kokoro voice embedding: {voice_path}")
        self._voices[voice] = arr
        return arr

    def _run_chunk(
        self,
        session: Any,
        vocab: dict[str, int],
        voice_table: np.ndarray,
        phonemes: str,
        speed: float,
    ) -> np.ndarray:
        token_ids = [vocab[ch] for ch in phonemes if ch in vocab]
        if not token_ids:
            return np.zeros(0, dtype=np.float32)

        audio_parts: list[np.ndarray] = []
        speed_arr = np.array([speed], dtype=np.float32)
        for start in range(0, len(token_ids), MAX_PHONEME_TOKENS):
            sub_ids = token_ids[start : start + MAX_PHONEME_TOKENS]
            style_idx = min(len(sub_ids), voice_table.shape[0] - 1)
            style = voice_table[style_idx]
            input_ids = np.array([[0, *sub_ids, 0]], dtype=np.int64)
            (waveform,) = session.run(
                None,
                {"input_ids": input_ids, "style": style, "speed": speed_arr},
            )
            samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
            if samples.size:
                audio_parts.append(samples)
        if not audio_parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(audio_parts) if len(audio_parts) > 1 else audio_parts[0]

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> Iterator[TtsChunk]:
        with self._lock:
            session, vocab = self._ensure_loaded()
            voice_id = voice if "_" in voice else "af_heart"
            voice_table = self._load_voice(voice_id)
            chunks = split_text_chunks(text)

            total_samples = 0
            chunk_index = 0
            for chunk_text in chunks:
                phonemes = phonemize_for_kokoro(
                    chunk_text,
                    lang_code=lang_code,
                    espeak_bin=self._espeak_bin,
                )
                samples = self._run_chunk(session, vocab, voice_table, phonemes, speed)
                if samples.size == 0:
                    continue

                offset_ms = int(
                    round((total_samples / float(KOKORO_SAMPLE_RATE)) * 1000)
                )
                chunk_dur_ms = int(
                    round((int(samples.size) / float(KOKORO_SAMPLE_RATE)) * 1000)
                )
                words = estimate_chunk_word_timings(
                    chunk_text, offset_ms=offset_ms, duration_ms=chunk_dur_ms
                )
                clipped = np.clip(samples, -1.0, 1.0)
                pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
                total_samples += int(samples.size)
                yield TtsChunk(
                    index=chunk_index,
                    text=chunk_text,
                    pcm16=pcm16,
                    sample_rate=KOKORO_SAMPLE_RATE,
                    duration_ms=chunk_dur_ms,
                    offset_ms=offset_ms,
                    words=words,
                )
                chunk_index += 1

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> TtsResult:
        pcm_parts: list[bytes] = []
        words: list[TtsWordTiming] = []
        duration_ms = 0
        for chunk in self.synthesize_stream(
            text, voice=voice, speed=speed, lang_code=lang_code
        ):
            pcm_parts.append(chunk.pcm16)
            words.extend(chunk.words)
            duration_ms = chunk.offset_ms + chunk.duration_ms
        return TtsResult(
            pcm16=b"".join(pcm_parts),
            sample_rate=KOKORO_SAMPLE_RATE,
            duration_ms=duration_ms,
            words=words,
        )


KokoroTtsBackend = KokoroOnnxTtsBackend


def _create_default_tts_backend() -> TtsBackend:
    choice = (os.environ.get("VII_TTS_BACKEND") or DEFAULT_TTS_BACKEND).strip().lower()
    if choice == "kokoro":
        return KokoroOnnxTtsBackend()
    from assistant.inference.pocket_tts import PocketTtsOnnxBackend

    return PocketTtsOnnxBackend()


class TtsService:
    """Thread-safe TTS service facade owned by the inference server."""

    def __init__(
        self,
        backend: TtsBackend | None = None,
        *,
        max_pending: int = MAX_PENDING_TTS_JOBS,
    ) -> None:
        self._backend: TtsBackend = backend or _create_default_tts_backend()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vii-tts")
        self._max_pending = max(1, int(max_pending))
        self._pending = 0
        self._pending_lock = threading.Lock()

    def validate_params(
        self,
        text: str,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> tuple[str, str, float, str]:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("text must not be empty")
        if len(clean_text) > MAX_TTS_CHARS:
            raise ValueError(
                f"text exceeds maximum length of {MAX_TTS_CHARS} characters"
            )
        if not (0.5 <= speed <= 2.0):
            raise ValueError("speed must be between 0.5 and 2.0")
        clean_voice = voice.strip() or DEFAULT_VOICE
        if not VOICE_ID_RE.match(clean_voice):
            raise ValueError(
                f"Invalid voice ID {clean_voice!r}; expected a catalog ID like 'alba' or 'af_heart'"
            )
        clean_lang = lang_code.strip() or DEFAULT_LANG_CODE
        if clean_lang not in VALID_LANG_CODES:
            raise ValueError(
                f"Invalid lang_code {clean_lang!r}; expected one of {sorted(VALID_LANG_CODES)}"
            )
        return clean_text, clean_voice, speed, clean_lang

    def synthesize(
        self,
        text: str,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> TtsResult:
        clean_text, clean_voice, clean_speed, clean_lang = self.validate_params(
            text, voice=voice, speed=speed, lang_code=lang_code
        )
        return self._backend.synthesize(
            clean_text, voice=clean_voice, speed=clean_speed, lang_code=clean_lang
        )

    async def synthesize_async(
        self,
        text: str,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> TtsResult:
        clean_text, clean_voice, clean_speed, clean_lang = self.validate_params(
            text, voice=voice, speed=speed, lang_code=lang_code
        )
        with self._pending_lock:
            if self._pending >= self._max_pending:
                raise TtsBusyError("TTS synthesis queue is full; retry shortly")
            self._pending += 1
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                self._executor,
                lambda: self._backend.synthesize(
                    clean_text,
                    voice=clean_voice,
                    speed=clean_speed,
                    lang_code=clean_lang,
                ),
            )
        finally:
            with self._pending_lock:
                self._pending -= 1

    def _iter_backend_chunks(
        self,
        text: str,
        *,
        voice: str,
        speed: float,
        lang_code: str,
    ) -> Iterator[TtsChunk]:
        stream_fn = getattr(self._backend, "synthesize_stream", None)
        if callable(stream_fn):
            yield from stream_fn(text, voice=voice, speed=speed, lang_code=lang_code)
            return
        res = self._backend.synthesize(
            text, voice=voice, speed=speed, lang_code=lang_code
        )
        if res.pcm16:
            yield TtsChunk(
                index=0,
                text=text,
                pcm16=res.pcm16,
                sample_rate=res.sample_rate,
                duration_ms=res.duration_ms,
                offset_ms=0,
                words=res.words,
            )

    async def synthesize_stream_async(
        self,
        text: str,
        *,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = DEFAULT_LANG_CODE,
    ) -> AsyncIterator[TtsChunk]:
        """Validate params, claim a queue slot, and yield `TtsChunk`s as they finish."""
        clean_text, clean_voice, clean_speed, clean_lang = self.validate_params(
            text, voice=voice, speed=speed, lang_code=lang_code
        )
        with self._pending_lock:
            if self._pending >= self._max_pending:
                raise TtsBusyError("TTS synthesis queue is full; retry shortly")
            self._pending += 1

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_event = threading.Event()

        def _worker() -> None:
            try:
                for chunk in self._iter_backend_chunks(
                    clean_text,
                    voice=clean_voice,
                    speed=clean_speed,
                    lang_code=clean_lang,
                ):
                    if cancel_event.is_set():
                        break
                    loop.call_soon_threadsafe(q.put_nowait, ("chunk", chunk))
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            except BaseException as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(q.put_nowait, ("error", exc))

        fut = loop.run_in_executor(self._executor, _worker)
        try:
            while True:
                kind, payload = await q.get()
                if kind == "chunk":
                    yield payload
                elif kind == "error":
                    raise payload
                else:
                    break
        finally:
            cancel_event.set()
            try:
                await fut
            finally:
                with self._pending_lock:
                    self._pending -= 1

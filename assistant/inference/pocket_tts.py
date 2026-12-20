"""Pocket TTS text-to-speech backend via ONNX Runtime + SentencePiece.

Mirrors `KokoroOnnxTtsBackend` and `ParakeetTranscriber`: runs pre-exported
Pocket TTS ONNX weights directly on `onnxruntime` (zero PyTorch dependency)
and yields sentence/clause chunks incrementally for low-latency playback.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import struct
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from assistant.paths import CACHE_DIR

log = logging.getLogger(__name__)

POCKET_SAMPLE_RATE = 24000
POCKET_ONNX_REPO_ID = "vlapky/pocket-tts-onnx"
POCKET_DEFAULT_LANGUAGE = "english_2026-04"
POCKET_DEFAULT_PRECISION = "int8"
POCKET_DEFAULT_VOICE = "alba"
POCKET_DEFAULT_CACHE_DIR = CACHE_DIR / "models" / "pocket-tts-onnx"
POCKET_PREDEFINED_VOICES = frozenset(
    {"alba", "azelma", "cosette", "eponine", "fantine", "javert", "jean", "marius"}
)

_PTVB1_DTYPES: dict[int, Any] = {
    0: np.float32,
    1: np.int64,
    2: np.float16,
    3: np.int32,
    4: np.bool_,
}
_MANIFEST_DTYPES: dict[str, Any] = {
    "float32": np.float32,
    "float16": np.float16,
    "int64": np.int64,
    "bool": np.bool_,
}

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_BREAK_RE = re.compile(r"(?<=[,;:\u2014])\s+")
_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class PocketVoiceState:
    name: str
    tensors: dict[str, dict[str, np.ndarray]]


def parse_voices_bin(data: bytes) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Parse a Pocket TTS `PTVB1` binary voice-state archive into `{voice: {module: {key: ndarray}}}`."""
    if len(data) < 9 or data[:5] != b"PTVB1":
        raise ValueError("Invalid Pocket TTS voices.bin header (expected PTVB1)")
    offset = 5
    (num_voices,) = struct.unpack_from("<I", data, offset)
    offset += 4
    voices: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for _ in range(num_voices):
        (name_len,) = struct.unpack_from("<H", data, offset)
        offset += 2
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len
        (num_tensors,) = struct.unpack_from("<H", data, offset)
        offset += 2
        module_map: dict[str, dict[str, np.ndarray]] = {}
        for _ in range(num_tensors):
            (key_len,) = struct.unpack_from("<H", data, offset)
            offset += 2
            key = data[offset : offset + key_len].decode("utf-8")
            offset += key_len
            dt_code, ndim = struct.unpack_from("<BB", data, offset)
            offset += 2
            shape = struct.unpack_from(f"<{ndim}I", data, offset)
            offset += 4 * ndim
            (byte_len,) = struct.unpack_from("<I", data, offset)
            offset += 4
            dtype = _PTVB1_DTYPES.get(dt_code)
            if dtype is None:
                raise ValueError(f"Unsupported PTVB1 dtype code: {dt_code}")
            itemsize = np.dtype(dtype).itemsize
            expected_bytes = int(np.prod(shape, dtype=np.int64)) * itemsize
            if byte_len != expected_bytes:
                raise ValueError(
                    f"Corrupt PTVB1 tensor {key!r}: expected {expected_bytes} bytes, got {byte_len}"
                )
            arr = (
                np.frombuffer(
                    data, dtype=dtype, count=byte_len // itemsize, offset=offset
                )
                .reshape(shape)
                .copy()
            )
            offset += byte_len
            module_name, tensor_key = key.split("/", 1)
            module_map.setdefault(module_name, {})[tensor_key] = arr
        voices[name] = module_map
    return voices


def prepare_pocket_prompt(
    text: str,
    *,
    remove_semicolons: bool = False,
    pad_short_inputs: bool = False,
) -> tuple[str, int]:
    """Normalize a text chunk for Pocket TTS and estimate trailing frames after EOS."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return "", 1
    if remove_semicolons:
        clean = clean.replace(";", ",")
    word_count = len(clean.split())
    frames_after_eos_guess = 3 if word_count <= 4 else 1
    if not clean[0].isupper():
        clean = clean[0].upper() + clean[1:]
    if clean[-1].isalnum():
        clean = clean + "."
    if pad_short_inputs and word_count < 5:
        clean = " " * 8 + clean
    return clean, frames_after_eos_guess


def split_pocket_text_chunks(
    text: str,
    *,
    token_counter: Any = None,
    max_tokens: int = 50,
    first_chunk_clause_min_words: int = 6,
) -> list[str]:
    """Split text into natural sentence/clause chunks bounded by `max_tokens`.

    For the very first sentence, if it is long and contains a clause break
    (comma/semicolon/colon/em-dash) with at least `first_chunk_clause_min_words`
    words on the left and 4+ on the right, split there so first audio arrives faster.
    """
    clean = text.strip()
    if not clean:
        return []

    def _count(s: str) -> int:
        if token_counter is not None:
            return int(token_counter(s))
        # Conservative fallback when tokenizer is not injected in unit tests.
        return max(1, int(round(len(s.split()) * 1.4)))

    raw_sentences = [s.strip() for s in _SENTENCE_BREAK_RE.split(clean) if s.strip()]
    if not raw_sentences:
        return []

    # Fast-start split on the first sentence if it's long and has a clean clause boundary.
    if len(raw_sentences[0].split()) >= first_chunk_clause_min_words + 6:
        clauses = [
            c.strip() for c in _CLAUSE_BREAK_RE.split(raw_sentences[0]) if c.strip()
        ]
        if len(clauses) >= 2:
            head_parts: list[str] = []
            head_words = 0
            split_idx = -1
            for idx, clause in enumerate(clauses[:-1]):
                head_parts.append(clause)
                head_words += len(clause.split())
                tail_words = sum(len(c.split()) for c in clauses[idx + 1 :])
                if head_words >= first_chunk_clause_min_words and tail_words >= 4:
                    split_idx = idx + 1
                    break
            if split_idx > 0:
                first_head = " ".join(head_parts).strip()
                first_tail = " ".join(clauses[split_idx:]).strip()
                raw_sentences = [first_head, first_tail, *raw_sentences[1:]]

    chunks: list[str] = []
    for sentence in raw_sentences:
        if _count(sentence) <= max_tokens:
            chunks.append(sentence)
            continue

        # Split long sentences on clause punctuation first.
        clauses = [c.strip() for c in _CLAUSE_BREAK_RE.split(sentence) if c.strip()]
        if len(clauses) > 1:
            buf = ""
            for clause in clauses:
                candidate = f"{buf} {clause}".strip() if buf else clause
                if buf and _count(candidate) > max_tokens:
                    chunks.append(buf)
                    buf = clause
                else:
                    buf = candidate
            if buf:
                if _count(buf) <= max_tokens:
                    chunks.append(buf)
                else:
                    chunks.extend(_split_by_words(buf, _count, max_tokens))
            continue

        chunks.extend(_split_by_words(sentence, _count, max_tokens))

    return [c for c in chunks if c.strip()]


def _split_by_words(text: str, count_fn: Any, max_tokens: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    buf: list[str] = []
    for word in words:
        candidate = " ".join([*buf, word])
        if buf and count_fn(candidate) > max_tokens:
            out.append(" ".join(buf))
            buf = [word]
        else:
            buf.append(word)
    if buf:
        out.append(" ".join(buf))
    return out


def _make_filled_array(shape: list[int], dtype: Any, fill: str) -> np.ndarray:
    if fill == "nan":
        return np.full(shape, np.nan, dtype=dtype)
    if fill == "ones":
        return np.ones(shape, dtype=dtype)
    return np.zeros(shape, dtype=dtype)


def _init_state(manifest: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {
        entry["input_name"]: _make_filled_array(
            entry["shape"], _MANIFEST_DTYPES[entry["dtype"]], entry["fill"]
        )
        for entry in manifest
    }


def _clone_state(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in state.items()}


def _update_state_from_outputs(
    state: dict[str, np.ndarray],
    outputs: list[np.ndarray],
    manifest: list[dict[str, Any]],
    *,
    output_offset: int,
) -> None:
    for entry in manifest:
        state[entry["input_name"]] = outputs[output_offset + entry["index"]]


def _derive_step(module_state: dict[str, np.ndarray]) -> np.ndarray:
    if "step" in module_state:
        return np.asarray(module_state["step"], dtype=np.int64).reshape(1)
    if "offset" in module_state and "end_offset" not in module_state:
        return np.asarray(module_state["offset"], dtype=np.int64).reshape(1)
    if "current_end" in module_state:
        return np.array([module_state["current_end"].shape[0]], dtype=np.int64)
    return np.array([0], dtype=np.int64)


def _adapt_state_tensor(source: np.ndarray, entry: dict[str, Any]) -> np.ndarray:
    target_shape = tuple(entry["shape"])
    target_dtype = _MANIFEST_DTYPES[entry["dtype"]]
    src = np.asarray(source, dtype=target_dtype)
    if src.shape == target_shape:
        return src.copy()
    if src.size == int(np.prod(target_shape, dtype=np.int64)):
        return src.reshape(target_shape).copy()
    target = _make_filled_array(list(target_shape), target_dtype, entry["fill"])
    if src.ndim != len(target_shape):
        return target
    slices = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, target_shape))
    if all(s.start == s.stop for s in slices):
        return target
    target[slices] = src[slices]
    return target


def build_state_from_tensors(
    model_state: dict[str, dict[str, np.ndarray]],
    manifest: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    state = _init_state(manifest)
    for entry in manifest:
        module_state = model_state.get(entry["module"], {})
        tensor = module_state.get(entry["key"])
        if tensor is None and entry["key"] == "step":
            tensor = _derive_step(module_state)
        if tensor is None:
            continue
        state[entry["input_name"]] = _adapt_state_tensor(tensor, entry)
    return state


class PocketTtsOnnxBackend:
    """Lazy Pocket TTS ONNX Runtime backend with incremental chunk streaming."""

    TOKENS_PER_SECOND_ESTIMATE = 3.0
    GEN_SECONDS_PADDING = 2.0

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        repo_id: str | None = None,
        language: str | None = None,
        precision: str | None = None,
        device: str | None = None,
        temperature: float = 0.7,
        lsd_steps: int = 1,
        default_voice: str = POCKET_DEFAULT_VOICE,
    ) -> None:
        env_dir = os.environ.get("VII_POCKET_TTS_MODEL_DIR")
        self._model_dir = Path(model_dir or env_dir or POCKET_DEFAULT_CACHE_DIR)
        self._repo_id = (
            repo_id or os.environ.get("VII_POCKET_TTS_REPO_ID") or POCKET_ONNX_REPO_ID
        )
        raw_lang = (
            language
            or os.environ.get("VII_POCKET_TTS_LANGUAGE")
            or POCKET_DEFAULT_LANGUAGE
        )
        self._language = (
            POCKET_DEFAULT_LANGUAGE
            if raw_lang == "english"
            else raw_lang.replace("_2026_", "_2026-")
        )
        raw_precision = (
            precision
            or os.environ.get("VII_POCKET_TTS_PRECISION")
            or POCKET_DEFAULT_PRECISION
        )
        if raw_precision not in ("int8", "fp32"):
            raise ValueError(
                f"Invalid Pocket TTS precision {raw_precision!r}; expected 'int8' or 'fp32'"
            )
        self._precision = raw_precision
        # Pocket TTS is autoregressive (batch=1) and runs fastest on CPU threads;
        # allow explicit override via VII_POCKET_TTS_DEVICE=cuda if desired.
        self._device = device or os.environ.get("VII_POCKET_TTS_DEVICE") or "cpu"
        self._temperature = float(temperature)
        self._lsd_steps = max(1, int(lsd_steps))
        self._default_voice = default_voice

        self._loaded = False
        self._metadata: dict[str, Any] = {}
        self._tokenizer: Any = None
        self._text_conditioner: Any = None
        self._flow_lm_main: Any = None
        self._flow_lm_flow: Any = None
        self._mimi_decoder: Any = None
        self._flow_manifest: list[dict[str, Any]] = []
        self._mimi_manifest: list[dict[str, Any]] = []
        self._st_buffers: list[tuple[np.ndarray, np.ndarray]] = []
        self._voice_tensors: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        self._voice_state_cache: dict[str, dict[str, np.ndarray]] = {}
        self._sample_rate = POCKET_SAMPLE_RATE
        self._frame_rate = 12.5
        self._latent_dim = 32
        self._conditioning_dim = 1024
        self._max_token_per_chunk = 50
        self._remove_semicolons = False
        self._pad_short_inputs = False
        self._recommended_frames_after_eos: int | None = None
        self._lock = threading.Lock()

    def _resolve_asset(self, filename: str) -> Path:
        for candidate in (
            self._model_dir / self._language / filename,
            self._model_dir / filename,
        ):
            if candidate.is_file():
                return candidate
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "Pocket TTS ONNX asset not found locally and `huggingface_hub` is not installed"
            ) from exc
        rel = f"onnx/{self._language}/{filename}"
        try:
            return Path(hf_hub_download(self._repo_id, rel, local_files_only=True))
        except Exception:  # noqa: BLE001
            return Path(hf_hub_download(self._repo_id, rel))

    def _model_filename(self, stem: str) -> str:
        if self._precision == "int8":
            return f"{stem}_int8.onnx"
        return f"{stem}.onnx"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import onnxruntime as ort
        import sentencepiece as spm

        bundle_path = self._resolve_asset("bundle.json")
        self._metadata = json.loads(bundle_path.read_text(encoding="utf-8"))
        self._sample_rate = int(self._metadata.get("sample_rate", POCKET_SAMPLE_RATE))
        self._frame_rate = float(self._metadata.get("frame_rate", 12.5))
        self._latent_dim = int(self._metadata.get("latent_dim", 32))
        self._conditioning_dim = int(self._metadata.get("conditioning_dim", 1024))
        self._max_token_per_chunk = int(self._metadata.get("max_token_per_chunk", 50))
        self._remove_semicolons = bool(self._metadata.get("remove_semicolons", False))
        self._pad_short_inputs = bool(
            self._metadata.get("pad_with_spaces_for_short_inputs", False)
        )
        self._recommended_frames_after_eos = self._metadata.get(
            "model_recommended_frames_after_eos"
        )
        self._flow_manifest = list(self._metadata["flow_lm_state_manifest"])
        self._mimi_manifest = list(self._metadata["mimi_state_manifest"])

        tok_file = str(self._metadata.get("tokenizer_file", "tokenizer.model"))
        tok_path = self._resolve_asset(tok_file)
        tokenizer = spm.SentencePieceProcessor()
        tokenizer.Load(str(tok_path))
        self._tokenizer = tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(os.cpu_count() or 4, 4)
        opts.inter_op_num_threads = 1

        available = set(ort.get_available_providers())
        if self._device == "cuda" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        log.info(
            "Loading Pocket TTS ONNX language=%s precision=%s providers=%s",
            self._language,
            self._precision,
            providers,
        )
        self._text_conditioner = ort.InferenceSession(
            str(self._resolve_asset("text_conditioner.onnx")),
            sess_options=opts,
            providers=providers,
        )
        self._flow_lm_main = ort.InferenceSession(
            str(self._resolve_asset(self._model_filename("flow_lm_main"))),
            sess_options=opts,
            providers=providers,
        )
        self._flow_lm_flow = ort.InferenceSession(
            str(self._resolve_asset(self._model_filename("flow_lm_flow"))),
            sess_options=opts,
            providers=providers,
        )
        self._mimi_decoder = ort.InferenceSession(
            str(self._resolve_asset(self._model_filename("mimi_decoder"))),
            sess_options=opts,
            providers=providers,
        )

        dt = 1.0 / self._lsd_steps
        self._st_buffers = [
            (
                np.array([[j / self._lsd_steps]], dtype=np.float32),
                np.array([[(j / self._lsd_steps) + dt]], dtype=np.float32),
            )
            for j in range(self._lsd_steps)
        ]

        voices_path = self._resolve_asset("voices.bin")
        self._voice_tensors = parse_voices_bin(voices_path.read_bytes())
        self._loaded = True

    def _resolve_voice_name(self, voice: str) -> str:
        clean = (voice or "").strip()
        if clean in self._voice_tensors:
            return clean
        if self._default_voice in self._voice_tensors:
            if clean and clean != self._default_voice:
                log.debug(
                    "Pocket TTS voice %r not in bundle; falling back to %r",
                    clean,
                    self._default_voice,
                )
            return self._default_voice
        if self._voice_tensors:
            return next(iter(self._voice_tensors))
        raise RuntimeError("Pocket TTS bundle contains no predefined voices")

    def _get_voice_state(self, voice: str) -> dict[str, np.ndarray]:
        name = self._resolve_voice_name(voice)
        cached = self._voice_state_cache.get(name)
        if cached is not None:
            return _clone_state(cached)
        state = build_state_from_tensors(self._voice_tensors[name], self._flow_manifest)
        self._voice_state_cache[name] = _clone_state(state)
        return state

    def _estimate_max_frames(self, token_count: int) -> int:
        gen_len_sec = (
            token_count / self.TOKENS_PER_SECOND_ESTIMATE + self.GEN_SECONDS_PADDING
        )
        return max(16, int(np.ceil(gen_len_sec * self._frame_rate)))

    def _run_flow_lm_chunk(
        self,
        base_state: dict[str, np.ndarray],
        text_ids: np.ndarray,
        frames_after_eos: int,
    ) -> Iterator[np.ndarray]:
        state = _clone_state(base_state)
        text_embeddings = self._text_conditioner.run(None, {"token_ids": text_ids})[0]
        if text_embeddings.ndim == 2:
            text_embeddings = text_embeddings[None]

        empty_seq = np.zeros((1, 0, self._latent_dim), dtype=np.float32)
        empty_text = np.zeros((1, 0, self._conditioning_dim), dtype=np.float32)

        result = self._flow_lm_main.run(
            None,
            {"sequence": empty_seq, "text_embeddings": text_embeddings, **state},
        )
        _update_state_from_outputs(state, result, self._flow_manifest, output_offset=2)

        curr = np.full((1, 1, self._latent_dim), np.nan, dtype=np.float32)
        eos_step: int | None = None
        frame_limit = self._estimate_max_frames(int(text_ids.shape[1]))
        dt = 1.0 / self._lsd_steps

        for step in range(frame_limit):
            result = self._flow_lm_main.run(
                None,
                {"sequence": curr, "text_embeddings": empty_text, **state},
            )
            conditioning = result[0]
            eos_logit = result[1]
            _update_state_from_outputs(
                state, result, self._flow_manifest, output_offset=2
            )

            if float(eos_logit[0][0]) > -4.0 and eos_step is None:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break

            if self._temperature > 0:
                std = float(np.sqrt(self._temperature))
                x = np.random.normal(0.0, std, (1, self._latent_dim)).astype(np.float32)
            else:
                x = np.zeros((1, self._latent_dim), dtype=np.float32)

            for s_arr, t_arr in self._st_buffers:
                flow = self._flow_lm_flow.run(
                    None,
                    {"c": conditioning, "s": s_arr, "t": t_arr, "x": x},
                )[0]
                x = x + flow * dt

            latent = x.reshape(1, 1, self._latent_dim)
            yield latent
            curr = latent

    def _synthesize_chunk_samples(
        self, base_state: dict[str, np.ndarray], chunk_text: str
    ) -> np.ndarray:
        prepared, eos_guess = prepare_pocket_prompt(
            chunk_text,
            remove_semicolons=self._remove_semicolons,
            pad_short_inputs=self._pad_short_inputs,
        )
        if not prepared:
            return np.zeros(0, dtype=np.float32)

        effective_eos = (
            int(self._recommended_frames_after_eos)
            if self._recommended_frames_after_eos is not None
            else (eos_guess + 2)
        )
        token_ids = np.array(self._tokenizer.Encode(prepared), dtype=np.int64).reshape(
            1, -1
        )
        if token_ids.shape[1] == 0:
            return np.zeros(0, dtype=np.float32)

        # Overlap Mimi audio decoding with flow-LM generation on a worker thread.
        latent_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        audio_parts: list[np.ndarray] = []
        decode_error: list[BaseException] = []

        def _decode_worker() -> None:
            try:
                mimi_state = _init_state(self._mimi_manifest)
                buffered: list[np.ndarray] = []
                decoded = 0
                decode_batch = 12
                while True:
                    item = latent_queue.get()
                    if item is None:
                        break
                    buffered.append(item)
                    if len(buffered) - decoded >= decode_batch:
                        batch = np.concatenate(
                            buffered[decoded : decoded + decode_batch], axis=1
                        )
                        res = self._mimi_decoder.run(
                            None, {"latent": batch, **mimi_state}
                        )
                        audio_parts.append(
                            np.asarray(res[0], dtype=np.float32).reshape(-1)
                        )
                        _update_state_from_outputs(
                            mimi_state, res, self._mimi_manifest, output_offset=1
                        )
                        decoded += decode_batch
                if decoded < len(buffered):
                    batch = np.concatenate(buffered[decoded:], axis=1)
                    res = self._mimi_decoder.run(None, {"latent": batch, **mimi_state})
                    audio_parts.append(np.asarray(res[0], dtype=np.float32).reshape(-1))
            except BaseException as exc:  # noqa: BLE001
                decode_error.append(exc)

        decoder = threading.Thread(target=_decode_worker, daemon=True)
        decoder.start()
        try:
            for latent in self._run_flow_lm_chunk(base_state, token_ids, effective_eos):
                latent_queue.put(latent)
        finally:
            latent_queue.put(None)
            decoder.join()

        if decode_error:
            raise decode_error[0]
        if not audio_parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(audio_parts) if len(audio_parts) > 1 else audio_parts[0]

    def synthesize_stream(
        self,
        text: str,
        *,
        voice: str = POCKET_DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = "a",
    ) -> Iterator[Any]:
        """Yield `TtsChunk` objects sequentially as each sentence/clause finishes."""
        del speed, lang_code  # Speed is handled client-side (pitch-preserving).
        from assistant.inference.tts_service import (
            TtsChunk,
            estimate_chunk_word_timings,
        )

        with self._lock:
            self._ensure_loaded()
            base_state = self._get_voice_state(voice)
            chunks = split_pocket_text_chunks(
                text,
                token_counter=lambda s: len(self._tokenizer.Encode(s)),
                max_tokens=self._max_token_per_chunk,
            )
            total_samples = 0
            chunk_index = 0
            for chunk_text in chunks:
                samples = self._synthesize_chunk_samples(base_state, chunk_text)
                if samples.size == 0:
                    continue
                offset_ms = int(
                    round((total_samples / float(self._sample_rate)) * 1000)
                )
                duration_ms = int(
                    round((int(samples.size) / float(self._sample_rate)) * 1000)
                )
                words = estimate_chunk_word_timings(
                    chunk_text, offset_ms=offset_ms, duration_ms=duration_ms
                )
                clipped = np.clip(samples, -1.0, 1.0)
                pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
                total_samples += int(samples.size)
                yield TtsChunk(
                    index=chunk_index,
                    text=chunk_text,
                    pcm16=pcm16,
                    sample_rate=self._sample_rate,
                    duration_ms=duration_ms,
                    offset_ms=offset_ms,
                    words=words,
                )
                chunk_index += 1

    def synthesize(
        self,
        text: str,
        *,
        voice: str = POCKET_DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = "a",
    ) -> Any:
        from assistant.inference.tts_service import TtsResult, TtsWordTiming

        pcm_parts: list[bytes] = []
        words: list[TtsWordTiming] = []
        total_duration_ms = 0
        sample_rate = self._sample_rate
        for chunk in self.synthesize_stream(
            text, voice=voice, speed=speed, lang_code=lang_code
        ):
            pcm_parts.append(chunk.pcm16)
            words.extend(chunk.words)
            total_duration_ms = chunk.offset_ms + chunk.duration_ms
            sample_rate = chunk.sample_rate
        return TtsResult(
            pcm16=b"".join(pcm_parts),
            sample_rate=sample_rate,
            duration_ms=total_duration_ms,
            words=words,
        )

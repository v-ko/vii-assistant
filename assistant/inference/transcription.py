"""Speech-to-text transcribers for Parakeet TDT (ONNX Runtime) and sherpa-onnx NeMo transducers."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from assistant.inference.transcription_types import TranscriptionResult, WordTimestamp

log = logging.getLogger(__name__)


def _resample_if_needed(
    audio: np.ndarray, sample_rate: int, target_rate: int
) -> np.ndarray:
    """Linearly resample mono float32 audio when *sample_rate* differs from *target_rate*."""
    if sample_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    ratio = target_rate / sample_rate
    new_len = int(len(audio) * ratio)
    indices = np.arange(new_len) / ratio
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


def _pad_audio(
    audio: np.ndarray,
    *,
    sample_rate: int,
    prepend_silence_s: float,
    min_duration_s: float,
) -> np.ndarray:
    """Prepend left-context silence and pad short clips up to *min_duration_s*."""
    pre_pad = int(prepend_silence_s * sample_rate)
    min_samples = int(min_duration_s * sample_rate)
    post_pad = max(0, min_samples - len(audio))
    return np.concatenate(
        [
            np.zeros(pre_pad, dtype=np.float32),
            audio,
            np.zeros(post_pad, dtype=np.float32),
        ]
    )


def tokens_and_timestamps_to_words(
    tokens: Sequence[str],
    timestamps: Sequence[float],
    durations: Sequence[float] | None = None,
    *,
    offset_s: float = 0.0,
    max_duration_s: float | None = None,
) -> list[WordTimestamp]:
    """Group subword pieces with per-token timestamps into WordTimestamps.

    Handles both SentencePiece ``▁`` markers and leading ASCII spaces (which
    ``sherpa-onnx`` emits in ``result.tokens``), skips special ``<...>`` tokens,
    subtracts prepended silence *offset_s*, and clamps endpoints to
    ``[0.0, max_duration_s]``.
    """
    if not tokens or not timestamps:
        return []

    filtered: list[tuple[str, float, float]] = []
    n = min(len(tokens), len(timestamps))
    for i in range(n):
        raw = str(tokens[i])
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("<") and stripped.endswith(">"):
            continue
        raw_start = float(timestamps[i]) - offset_s
        dur = 0.0
        if durations is not None and i < len(durations):
            dur = max(0.0, float(durations[i]))
        raw_end = raw_start + dur
        if max_duration_s is not None and raw_start >= max_duration_s:
            continue
        start = max(0.0, raw_start)
        end = max(start, raw_end)
        if max_duration_s is not None:
            start = min(start, max_duration_s)
            end = min(end, max_duration_s)
        filtered.append((raw, start, end))

    if not filtered:
        return []

    words: list[WordTimestamp] = []
    current_word = ""
    word_start = filtered[0][1]
    word_end = filtered[0][2]

    for raw, start, tok_end in filtered:
        starts_new_word = raw.startswith("▁") or raw.startswith(" ")
        piece = raw.lstrip("▁ ")
        if not piece:
            continue
        if starts_new_word and current_word:
            words.append(
                WordTimestamp(
                    word=current_word,
                    start=word_start,
                    end=max(word_start, word_end),
                )
            )
            current_word = piece
            word_start = start
            word_end = tok_end
        else:
            if not current_word:
                word_start = start
            current_word += piece
            word_end = max(word_end, tok_end)

    if current_word:
        words.append(
            WordTimestamp(
                word=current_word,
                start=word_start,
                end=max(word_start, word_end),
            )
        )

    return words


def _validate_sherpa_tokens_file(tokens_path: Path) -> None:
    """Pre-validate tokens.txt so malformed files fail as ValueError instead of C++ _Exit."""
    if not tokens_path.is_file():
        raise FileNotFoundError(f"Missing sherpa-onnx tokens file: {tokens_path}")
    try:
        text = tokens_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Invalid UTF-8 in sherpa-onnx tokens file: {tokens_path}"
        ) from exc
    seen_ids: set[int] = set()
    has_blk = False
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            raise ValueError(
                f"Malformed tokens.txt line {line_no} in {tokens_path}: {raw_line!r}"
            )
        tok, id_str = parts
        try:
            tok_id = int(id_str)
        except ValueError as exc:
            raise ValueError(
                f"Non-integer token id at line {line_no} in {tokens_path}: {id_str!r}"
            ) from exc
        if tok_id < 0 or tok_id in seen_ids:
            raise ValueError(
                f"Invalid or duplicate token id {tok_id} at line {line_no} in {tokens_path}"
            )
        seen_ids.add(tok_id)
        if tok == "<blk>":
            has_blk = True
    if not seen_ids or not has_blk:
        raise ValueError(
            f"Invalid sherpa-onnx NeMo tokens table in {tokens_path} (missing entries or <blk>)"
        )


class ParakeetTranscriber:
    """Runs Parakeet TDT inference via ONNX Runtime on GPU or CPU."""

    VOCAB_SIZE = 8193
    NUM_DURATIONS = 5  # TDT durations 0-4
    BLANK_ID = 8192  # <blk> is the last vocab token
    SPECIAL_TOKEN_IDS = set(range(17))  # <unk>, <|nospeech|>, <pad>, etc.
    SUBSAMPLING_FACTOR = 8
    SAMPLE_RATE = 16000
    HOP_LENGTH = 160  # 10ms at 16kHz
    PREPEND_SILENCE_S = 1.0  # Silence to prepend for conv subsampling context. Without that often the first words were not transcribed.
    MIN_AUDIO_DURATION_S = 3.0  # Pad short recordings with silence up to this duration. Arguably improves accuracy on short clips.

    def __init__(self, model_dir: str | Path, device: str = "cuda"):
        model_dir = Path(model_dir)

        providers = self._get_providers(device)

        self.preprocessor = ort.InferenceSession(
            str(model_dir / "nemo128.onnx"), providers=providers
        )
        self.encoder = ort.InferenceSession(
            str(model_dir / "encoder-model.int8.onnx"), providers=providers
        )
        self.decoder_joint = ort.InferenceSession(
            str(model_dir / "decoder_joint-model.int8.onnx"), providers=providers
        )

        self.vocab = self._load_vocab(model_dir / "vocab.txt")

    def _get_providers(self, device: str) -> list[str]:
        if device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _load_vocab(self, path: Path) -> list[str]:
        vocab = []
        with open(path) as f:
            for line in f:
                token = line.split()[0] if line.strip() else ""
                vocab.append(token)
        return vocab

    def transcribe(
        self, audio: np.ndarray, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """Transcribe audio samples to text with word timestamps.

        Args:
            audio: float32 array of audio samples, normalized to [-1, 1].
            sample_rate: Sample rate of audio (will resample if != 16000).
        """
        audio = _resample_if_needed(audio, sample_rate, self.SAMPLE_RATE)
        audio = _pad_audio(
            audio,
            sample_rate=self.SAMPLE_RATE,
            prepend_silence_s=self.PREPEND_SILENCE_S,
            min_duration_s=self.MIN_AUDIO_DURATION_S,
        )

        # Run preprocessor
        waveforms = audio.reshape(1, -1).astype(np.float32)
        waveforms_lens = np.array([audio.shape[0]], dtype=np.int64)

        features, features_lens = self.preprocessor.run(
            None, {"waveforms": waveforms, "waveforms_lens": waveforms_lens}
        )

        # Run encoder
        encoder_out, encoded_lengths = self.encoder.run(
            None, {"audio_signal": features, "length": features_lens}
        )

        # TDT greedy decode
        tokens, frame_indices = self._tdt_greedy_decode(encoder_out, encoded_lengths)

        # Build result with timestamps
        words = self._tokens_to_words_with_timestamps(tokens, frame_indices)
        text = " ".join(w.word for w in words)

        return TranscriptionResult(text=text, words=words)

    def _tdt_greedy_decode(
        self, encoder_out: np.ndarray, encoded_lengths: np.ndarray
    ) -> tuple[list[int], list[int]]:
        """TDT greedy decoding loop.

        Returns list of token IDs and their corresponding encoder frame indices.
        """
        batch_size = encoder_out.shape[0]
        assert batch_size == 1, "Only batch_size=1 supported"

        num_frames = int(encoded_lengths[0])

        # Initial decoder state
        targets = np.zeros((1, 1), dtype=np.int32)
        target_length = np.array([1], dtype=np.int32)
        states_1 = np.zeros((2, 1, 640), dtype=np.float32)
        states_2 = np.zeros((2, 1, 640), dtype=np.float32)

        tokens = []
        frame_indices = []
        frame_idx = 0
        max_tokens_per_frame = 10  # safety limit

        while frame_idx < num_frames:
            tokens_this_frame = 0

            while tokens_this_frame < max_tokens_per_frame:
                # Get encoder output for current frame
                enc_frame = encoder_out[:, :, frame_idx : frame_idx + 1]

                outputs, _, out_states_1, out_states_2 = self.decoder_joint.run(
                    None,
                    {
                        "encoder_outputs": enc_frame,
                        "targets": targets,
                        "target_length": target_length,
                        "input_states_1": states_1,
                        "input_states_2": states_2,
                    },
                )

                # outputs shape: [1, 1, 1, 8198]
                logits = outputs[0, 0, 0]  # [8198]
                token_logits = logits[: self.VOCAB_SIZE]
                duration_logits = logits[self.VOCAB_SIZE :]

                token_id = int(np.argmax(token_logits))
                duration = int(np.argmax(duration_logits))

                if token_id == self.BLANK_ID:
                    # Blank: advance by duration (minimum 1)
                    frame_idx += max(1, duration)
                    break
                else:
                    # Non-blank: emit token
                    tokens.append(token_id)
                    frame_indices.append(frame_idx)
                    tokens_this_frame += 1

                    # Update decoder state
                    targets = np.array([[token_id]], dtype=np.int32)
                    states_1 = out_states_1
                    states_2 = out_states_2

                    # TDT: advance by duration after emitting
                    if duration > 0:
                        frame_idx += duration
                        break

        return tokens, frame_indices

    def _tokens_to_words_with_timestamps(
        self, tokens: list[int], frame_indices: list[int]
    ) -> list[WordTimestamp]:
        """Convert token IDs and frame indices to words with timestamps."""
        if not tokens:
            return []

        # Decode tokens to text pieces, filtering special tokens
        filtered = [
            (self.vocab[t], fi)
            for t, fi in zip(tokens, frame_indices)
            if t not in self.SPECIAL_TOKEN_IDS
        ]
        if not filtered:
            return []
        pieces, frame_indices = zip(*filtered)
        pieces = list(pieces)
        frame_indices = list(frame_indices)

        # Group into words (SentencePiece uses ▁ as word boundary)
        words = []
        current_word = ""
        word_start_frame = frame_indices[0] if frame_indices else 0
        word_end_frame = word_start_frame

        for i, piece in enumerate(pieces):
            if piece.startswith("▁") and current_word:
                # End previous word
                words.append(
                    WordTimestamp(
                        word=current_word,
                        start=self._frame_to_time(word_start_frame),
                        end=self._frame_to_time(word_end_frame),
                    )
                )
                current_word = piece.lstrip("▁")
                word_start_frame = frame_indices[i]
            else:
                current_word += piece.lstrip("▁")

            word_end_frame = frame_indices[i]

        # Last word
        if current_word:
            words.append(
                WordTimestamp(
                    word=current_word,
                    start=self._frame_to_time(word_start_frame),
                    end=self._frame_to_time(word_end_frame),
                )
            )

        return words

    def _frame_to_time(self, frame_idx: int) -> float:
        """Convert encoder frame index to time in seconds."""
        # Each encoder frame corresponds to SUBSAMPLING_FACTOR * HOP_LENGTH samples
        sample_idx = frame_idx * self.SUBSAMPLING_FACTOR * self.HOP_LENGTH
        time_s = sample_idx / self.SAMPLE_RATE - self.PREPEND_SILENCE_S
        return max(0.0, time_s)


class SherpaTransducerTranscriber:
    """Runs NeMo TDT/Transducer ONNX models (e.g. TranscribePsy2-0.6B) via sherpa-onnx."""

    SAMPLE_RATE = 16000
    PREPEND_SILENCE_S = 1.0
    MIN_AUDIO_DURATION_S = 3.0

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cuda",
        *,
        recognizer: Any | None = None,
    ) -> None:
        self._model_dir = Path(model_dir)
        self._recognizer = recognizer or self._build_recognizer(self._model_dir, device)

    @staticmethod
    def _build_recognizer(model_dir: Path, device: str) -> Any:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is required for this ASR model (install `sherpa-onnx`)"
            ) from exc

        tokens_path = model_dir / "tokens.txt"
        _validate_sherpa_tokens_file(tokens_path)
        for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
            fp = model_dir / name
            if not fp.is_file() or fp.stat().st_size <= 0:
                raise FileNotFoundError(f"Missing sherpa-onnx model file: {fp}")

        kwargs = {
            "encoder": str(model_dir / "encoder.int8.onnx"),
            "decoder": str(model_dir / "decoder.int8.onnx"),
            "joiner": str(model_dir / "joiner.int8.onnx"),
            "tokens": str(tokens_path),
            "num_threads": min(os.cpu_count() or 4, 4),
            "sample_rate": SherpaTransducerTranscriber.SAMPLE_RATE,
            "decoding_method": "greedy_search",
            "model_type": "nemo_transducer",
        }

        if device == "cuda":
            try:
                log.info(
                    "Loading sherpa-onnx NeMo transducer from %s (cuda)", model_dir
                )
                return sherpa_onnx.OfflineRecognizer.from_transducer(
                    **kwargs, provider="cuda"
                )
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "sherpa-onnx CUDA init failed (%s); falling back to CPU", exc
                )

        log.info("Loading sherpa-onnx NeMo transducer from %s (cpu)", model_dir)
        return sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs, provider="cpu")

    def transcribe(
        self, audio: np.ndarray, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """Transcribe audio samples to text with word timestamps."""
        audio = _resample_if_needed(audio, sample_rate, self.SAMPLE_RATE)
        clip_duration_s = len(audio) / float(self.SAMPLE_RATE)
        audio = _pad_audio(
            audio,
            sample_rate=self.SAMPLE_RATE,
            prepend_silence_s=self.PREPEND_SILENCE_S,
            min_duration_s=self.MIN_AUDIO_DURATION_S,
        )

        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.SAMPLE_RATE, audio)
        self._recognizer.decode_stream(stream)
        res = stream.result

        tokens = list(getattr(res, "tokens", []) or [])
        timestamps = list(getattr(res, "timestamps", []) or [])
        durations = getattr(res, "durations", None)
        words = tokens_and_timestamps_to_words(
            tokens,
            timestamps,
            list(durations) if durations is not None else None,
            offset_s=self.PREPEND_SILENCE_S,
            max_duration_s=clip_duration_s,
        )
        raw_text = str(getattr(res, "text", "") or "").strip()
        text = raw_text or " ".join(w.word for w in words)
        return TranscriptionResult(text=text, words=words)

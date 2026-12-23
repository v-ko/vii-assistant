"""Speech-to-text transcribers for NeMo Parakeet / TranscribePsy2 TDT via ONNX Runtime."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from assistant.inference.transcription_types import TranscriptionResult, WordTimestamp

if TYPE_CHECKING:
    import onnxruntime as ort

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


def _create_ort_session(path: Path, providers: list[str]) -> "ort.InferenceSession":
    """Create an ONNX Runtime session, falling back to CPU if CUDA provider fails."""
    import onnxruntime as ort

    try:
        return ort.InferenceSession(str(path), providers=providers)
    except Exception as exc:  # noqa: BLE001
        if "CUDAExecutionProvider" not in providers:
            raise
        log.warning(
            "ONNX CUDAExecutionProvider failed for %s (%s); falling back to CPU",
            path.name,
            exc,
        )
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def tokens_and_timestamps_to_words(
    tokens: Sequence[str],
    timestamps: Sequence[float],
    durations: Sequence[float] | None = None,
    *,
    offset_s: float = 0.0,
    max_duration_s: float | None = None,
) -> list[WordTimestamp]:
    """Group subword pieces with per-token timestamps into WordTimestamps.

    Handles SentencePiece ``▁`` markers and leading ASCII spaces, skips special
    ``<...>`` tokens, subtracts prepended silence *offset_s*, and clamps
    endpoints to ``[0.0, max_duration_s]``.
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


def load_nemo_tokens_table(tokens_path: Path) -> tuple[list[str], int]:
    """Parse a NeMo/sherpa ``tokens.txt`` (``<token> <id>``) into ``(id2token, blank_id)``."""
    if not tokens_path.is_file():
        raise FileNotFoundError(f"Missing tokens file: {tokens_path}")
    try:
        text = tokens_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in tokens file: {tokens_path}") from exc

    mapping: dict[int, str] = {}
    blank_id: int | None = None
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
        if tok_id < 0 or tok_id in mapping:
            raise ValueError(
                f"Invalid or duplicate token id {tok_id} at line {line_no} in {tokens_path}"
            )
        mapping[tok_id] = tok
        if tok == "<blk>":
            blank_id = tok_id

    if not mapping or blank_id is None:
        raise ValueError(
            f"Invalid NeMo tokens table in {tokens_path} (missing entries or <blk>)"
        )

    max_id = max(mapping)
    if len(mapping) != max_id + 1:
        raise ValueError(f"Non-contiguous token IDs in {tokens_path}")
    return [mapping[i] for i in range(max_id + 1)], blank_id


class ParakeetTranscriber:
    """Runs Parakeet TDT inference via ONNX Runtime on GPU or CPU (fused decoder_joint)."""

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

        self.preprocessor = _create_ort_session(model_dir / "nemo128.onnx", providers)
        self.encoder = _create_ort_session(
            model_dir / "encoder-model.int8.onnx", providers
        )
        self.decoder_joint = _create_ort_session(
            model_dir / "decoder_joint-model.int8.onnx", providers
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
            advanced = False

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
                    advanced = True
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
                        advanced = True
                        break

            if not advanced:
                # Hit max_tokens_per_frame with duration=0; force frame advance to prevent infinite loops.
                frame_idx += 1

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


class SplitParakeetTranscriber:
    """Runs split-graph NeMo TDT ONNX models (e.g. TranscribePsy2-0.6B) via ONNX Runtime.

    Uses ``nemo128.onnx``, ``encoder.int8.onnx``, ``decoder.int8.onnx``,
    ``joiner.int8.onnx``, and ``tokens.txt`` directly on ``onnxruntime`` (CUDA
    with CPU fallback) with zero external ASR runtime dependencies.
    """

    SAMPLE_RATE = 16000
    HOP_LENGTH = 160  # 10ms at 16kHz
    DEFAULT_SUBSAMPLING_FACTOR = 8
    DEFAULT_PRED_RNN_LAYERS = 2
    DEFAULT_PRED_HIDDEN = 640
    PREPEND_SILENCE_S = 1.0
    MIN_AUDIO_DURATION_S = 3.0

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cuda",
        *,
        preprocessor: Any | None = None,
        encoder: Any | None = None,
        decoder: Any | None = None,
        joiner: Any | None = None,
        vocab: list[str] | None = None,
        blank_id: int | None = None,
    ) -> None:
        model_dir = Path(model_dir)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )

        if vocab is not None and blank_id is not None:
            self.vocab = list(vocab)
            self.blank_id = int(blank_id)
        else:
            self.vocab, self.blank_id = load_nemo_tokens_table(model_dir / "tokens.txt")
        self.vocab_size = len(self.vocab)

        self.preprocessor = preprocessor or _create_ort_session(
            model_dir / "nemo128.onnx", providers
        )
        self.encoder = encoder or _create_ort_session(
            model_dir / "encoder.int8.onnx", providers
        )
        self.decoder = decoder or _create_ort_session(
            model_dir / "decoder.int8.onnx", providers
        )
        self.joiner = joiner or _create_ort_session(
            model_dir / "joiner.int8.onnx", providers
        )

        # Read architectural metadata from encoder when present.
        meta: dict[str, str] = {}
        get_meta = getattr(self.encoder, "get_modelmeta", None)
        if callable(get_meta):
            meta = dict(getattr(get_meta(), "custom_metadata_map", {}) or {})
        self.subsampling_factor = int(
            meta.get("subsampling_factor", self.DEFAULT_SUBSAMPLING_FACTOR)
        )
        self.pred_rnn_layers = int(
            meta.get("pred_rnn_layers", self.DEFAULT_PRED_RNN_LAYERS)
        )
        self.pred_hidden = int(meta.get("pred_hidden", self.DEFAULT_PRED_HIDDEN))

        self._enc_in = [i.name for i in self.encoder.get_inputs()]
        self._enc_out = [o.name for o in self.encoder.get_outputs()]
        self._dec_in = [i.name for i in self.decoder.get_inputs()]
        self._dec_out = [o.name for o in self.decoder.get_outputs()]
        self._join_in = [i.name for i in self.joiner.get_inputs()]
        self._join_out = [o.name for o in self.joiner.get_outputs()]

    def _run_decoder(
        self, token_id: int, state0: np.ndarray, state1: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        target = np.array([[token_id]], dtype=np.int32)
        target_len = np.array([1], dtype=np.int32)
        decoder_out, _pred_len, next_s0, next_s1 = self.decoder.run(
            self._dec_out,
            {
                self._dec_in[0]: target,
                self._dec_in[1]: target_len,
                self._dec_in[2]: state0,
                self._dec_in[3]: state1,
            },
        )
        return decoder_out, next_s0, next_s1

    def _run_joiner(self, enc_frame: np.ndarray, decoder_out: np.ndarray) -> np.ndarray:
        (logits,) = self.joiner.run(
            self._join_out[:1],
            {
                self._join_in[0]: enc_frame,
                self._join_in[1]: decoder_out,
            },
        )
        return np.asarray(logits).reshape(-1)

    def _tdt_greedy_decode(
        self, encoder_out: np.ndarray, encoded_lengths: np.ndarray
    ) -> tuple[list[int], list[int], list[int]]:
        """Greedy TDT decoding with split decoder and joiner networks."""
        if encoder_out.shape[0] != 1:
            raise ValueError(f"Only batch_size=1 supported, got {encoder_out.shape[0]}")

        num_frames = int(encoded_lengths[0])
        state0 = np.zeros((self.pred_rnn_layers, 1, self.pred_hidden), dtype=np.float32)
        state1 = np.zeros((self.pred_rnn_layers, 1, self.pred_hidden), dtype=np.float32)
        decoder_out, state0_next, state1_next = self._run_decoder(
            self.blank_id, state0, state1
        )

        tokens: list[int] = []
        frame_indices: list[int] = []
        frame_durations: list[int] = []
        frame_idx = 0
        max_tokens_per_frame = 10

        while frame_idx < num_frames:
            tokens_this_frame = 0
            advanced = False
            while tokens_this_frame < max_tokens_per_frame:
                enc_frame = encoder_out[:, :, frame_idx : frame_idx + 1]
                logits = self._run_joiner(enc_frame, decoder_out)
                token_logits = logits[: self.vocab_size]
                duration_logits = logits[self.vocab_size :]

                token_id = int(np.argmax(token_logits))
                duration = (
                    int(np.argmax(duration_logits)) if duration_logits.size > 0 else 1
                )

                if token_id == self.blank_id:
                    frame_idx += max(1, duration)
                    advanced = True
                    break

                tokens.append(token_id)
                frame_indices.append(frame_idx)
                frame_durations.append(duration)
                tokens_this_frame += 1

                state0, state1 = state0_next, state1_next
                decoder_out, state0_next, state1_next = self._run_decoder(
                    token_id, state0, state1
                )
                if duration > 0:
                    frame_idx += duration
                    advanced = True
                    break

            if not advanced:
                # Hit max_tokens_per_frame with duration=0; force frame advance to prevent infinite loops.
                frame_idx += 1

        return tokens, frame_indices, frame_durations

    def transcribe(
        self, audio: np.ndarray, sample_rate: int = 16000
    ) -> TranscriptionResult:
        """Transcribe audio samples to text with word timestamps."""
        audio = _resample_if_needed(audio, sample_rate, self.SAMPLE_RATE)
        clip_duration_s = len(audio) / float(self.SAMPLE_RATE)
        padded = _pad_audio(
            audio,
            sample_rate=self.SAMPLE_RATE,
            prepend_silence_s=self.PREPEND_SILENCE_S,
            min_duration_s=self.MIN_AUDIO_DURATION_S,
        )

        waveforms = padded.reshape(1, -1).astype(np.float32)
        waveforms_lens = np.array([padded.shape[0]], dtype=np.int64)
        features, features_lens = self.preprocessor.run(
            None, {"waveforms": waveforms, "waveforms_lens": waveforms_lens}
        )

        encoder_out, encoded_lengths = self.encoder.run(
            self._enc_out[:2],
            {
                self._enc_in[0]: features,
                self._enc_in[1]: features_lens,
            },
        )

        token_ids, frame_indices, frame_durations = self._tdt_greedy_decode(
            encoder_out, encoded_lengths
        )

        frame_step_s = (self.subsampling_factor * self.HOP_LENGTH) / float(
            self.SAMPLE_RATE
        )
        pieces = [self.vocab[tid] for tid in token_ids]
        timestamps = [fi * frame_step_s for fi in frame_indices]
        durations = [max(1, fd) * frame_step_s for fd in frame_durations]

        words = tokens_and_timestamps_to_words(
            pieces,
            timestamps,
            durations,
            offset_s=self.PREPEND_SILENCE_S,
            max_duration_s=clip_duration_s,
        )
        text = " ".join(w.word for w in words)
        return TranscriptionResult(text=text, words=words)

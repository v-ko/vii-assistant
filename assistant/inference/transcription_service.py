"""Transcription model manager for chunk-level inference.

Chunking and stitching are intentionally handled on the client side.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from assistant.inference.model_registry import (
    DEFAULT_MODELS_CACHE_DIR,
    ModelNotDownloadedError,
    ModelNotFoundError,
    ModelRegistryService,
)
from assistant.inference.transcription import (
    ParakeetTranscriber,
    SplitParakeetTranscriber,
    TranscriptionResult,
)
from assistant.model_configs import ASR_MODEL_SPECS, DEFAULT_ASR_MODEL_KEY

log = logging.getLogger(__name__)

# Default cache location for models (kept for backward compatibility)
MODELS_CACHE_DIR = DEFAULT_MODELS_CACHE_DIR

_BACKEND_CLASSES: dict[str, type] = {
    "parakeet_onnx": ParakeetTranscriber,
    "nemo_tdt_split_onnx": SplitParakeetTranscriber,
}

# Model registry - maps model type string to config (kept for backward compatibility)
TRANSCRIPTION_MODELS: dict[str, dict[str, Any]] = {
    key: {
        "class": _BACKEND_CLASSES[spec["backend"]],
        "default_dir": MODELS_CACHE_DIR / key,
        "spec": spec,
    }
    for key, spec in ASR_MODEL_SPECS.items()
}


def _detect_device() -> str:
    """Detect ONNX Runtime CUDA provider without importing torch."""
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        return "cuda" if "CUDAExecutionProvider" in providers else "cpu"
    except ImportError:
        return "cpu"


class TranscriptionService:
    """Manages transcription models and serves chunk-level inference."""

    def __init__(
        self,
        device: str | None = None,
        *,
        registry: ModelRegistryService | None = None,
    ):
        self._device = device or _detect_device()
        self._registry = registry
        self._model: Any | None = None
        self._model_type: str | None = None
        self._state: str = "unloaded"  # "unloaded" | "loading" | "loaded" | "error"
        self._error: str = ""
        self._error_model_type: str | None = None
        self._infer_lock = threading.Lock()

    @property
    def loaded_model(self) -> str | None:
        return self._model_type

    @property
    def active_model(self) -> str | None:
        if self._registry is not None:
            return self._registry.get_active_model("asr")
        return self._model_type

    @property
    def state(self) -> str:
        return self._state

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "active_model": self.active_model,
            "loaded_model": self._model_type,
            "state": self._state,
            "error": self._error,
        }

    def get_runtime_states(self) -> dict[str, tuple[str, str]]:
        states: dict[str, tuple[str, str]] = {}
        if self._model_type is not None:
            states[self._model_type] = (self._state, self._error)
        elif self._state == "error" and self._error_model_type is not None:
            states[self._error_model_type] = ("error", self._error)
        return states

    def _resolve_model_dir(self, model_type: str, model_dir: str | None) -> Path:
        if model_dir is not None:
            return Path(model_dir)
        if self._registry is not None:
            if not self._registry.is_downloaded(model_type):
                raise ModelNotDownloadedError(
                    f"ASR model {model_type!r} is not downloaded yet. "
                    "Download it in Settings before activating or transcribing."
                )
            return self._registry.model_dir(model_type)
        return Path(TRANSCRIPTION_MODELS[model_type]["default_dir"])

    def _build_transcriber(self, model_type: str, dir_path: Path) -> Any:
        if model_type not in TRANSCRIPTION_MODELS:
            raise ModelNotFoundError(
                f"Unknown model type: {model_type}. "
                f"Available: {list(TRANSCRIPTION_MODELS.keys())}"
            )
        cls = TRANSCRIPTION_MODELS[model_type]["class"]
        return cls(model_dir=dir_path, device=self._device)

    def _load_locked(self, model_type: str, model_dir: str | None = None) -> None:
        """Load *model_type* while holding ``_infer_lock``."""
        if model_type not in TRANSCRIPTION_MODELS:
            raise ModelNotFoundError(
                f"Unknown model type: {model_type}. "
                f"Available: {list(TRANSCRIPTION_MODELS.keys())}"
            )
        if self._model_type == model_type and self._model is not None:
            return

        dir_path = self._resolve_model_dir(model_type, model_dir)
        self._release_locked()
        self._state = "loading"
        self._error = ""
        self._error_model_type = None
        try:
            self._model = self._build_transcriber(model_type, dir_path)
            self._model_type = model_type
            self._state = "loaded"
        except Exception as exc:
            self._model = None
            self._model_type = None
            self._state = "error"
            self._error = str(exc)
            self._error_model_type = model_type
            raise

    def _release_locked(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()
        self._model_type = None
        self._state = "unloaded"
        self._error = ""
        self._error_model_type = None

    def load_model(self, model_type: str, model_dir: str | None = None) -> None:
        """Load a transcription model (or reuse if already loaded)."""
        with self._infer_lock:
            self._load_locked(model_type, model_dir)

    def unload_model(self, model_type: str | None = None) -> None:
        """Release the currently loaded ASR model (optionally only if *model_type* matches)."""
        with self._infer_lock:
            if model_type is not None and self._model_type != model_type:
                return
            self._release_locked()

    def delete_model(self, model_type: str, *, force: bool = False) -> dict[str, Any]:
        """Serialize model deletion with activation/loading and key-specific unload."""
        if self._registry is None:
            raise RuntimeError(
                "TranscriptionService has no attached ModelRegistryService"
            )
        with self._infer_lock:
            if force and self._model_type == model_type:
                self._release_locked()
            entry = self._registry.delete_model(model_type, force=force)
            if self._model_type == model_type:
                self._release_locked()
            return entry

    def activate_model(self, model_type: str | None) -> dict[str, Any]:
        """Set the active ASR model (must be downloaded) and eagerly load/unload it."""
        if model_type is None:
            with self._infer_lock:
                self._release_locked()
                if self._registry is not None:
                    self._registry.set_active_model("asr", None)
            return self.get_state_dict()

        if model_type not in TRANSCRIPTION_MODELS:
            raise ModelNotFoundError(
                f"Unknown ASR model: {model_type}. "
                f"Available: {list(TRANSCRIPTION_MODELS.keys())}"
            )

        with self._infer_lock:
            # Verify downloaded before unloading/mutating persisted state.
            dir_path = self._resolve_model_dir(model_type, None)
            self._load_locked(model_type, str(dir_path))
            if self._registry is not None:
                self._registry.set_active_model("asr", model_type)
        return self.get_state_dict()

    def transcribe_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        model_type: str | None = None,
        model_dir: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe one audio chunk.

        When *model_type* is omitted, uses the server's active ASR model
        (falling back to DEFAULT_ASR_MODEL_KEY when running without a registry).
        Client code is responsible for chunking long audio and stitching outputs.
        """
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if not np.isfinite(audio).all():
            raise ValueError(
                "Audio contains non-finite (NaN/Inf) samples; expected float32 PCM"
            )
        with self._infer_lock:
            target = model_type
            if not target:
                target = self.active_model
            if not target and self._registry is None:
                target = DEFAULT_ASR_MODEL_KEY
            if not target:
                raise ModelNotDownloadedError(
                    "No active ASR model configured. "
                    "Download and activate an ASR model in Settings."
                )
            self._load_locked(target, model_dir)
            assert self._model is not None
            return self._model.transcribe(audio, sample_rate)

    # Backward-compat alias. New code should call transcribe_chunk().
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        model_type: str | None = None,
        model_dir: str | None = None,
    ) -> TranscriptionResult:
        return self.transcribe_chunk(audio, sample_rate, model_type, model_dir)

    def transcribe_file(
        self,
        path: str | Path,
        model_type: str | None = None,
        model_dir: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file."""
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32")
        # Convert to mono if stereo
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return self.transcribe_chunk(audio, sr, model_type, model_dir)

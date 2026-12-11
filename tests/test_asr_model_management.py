"""Workflow tests for ASR model registry, Sherpa transducer, and /models REST API."""

from __future__ import annotations

import asyncio
import base64
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from assistant.inference.model_registry import (
    ModelConflictError,
    ModelNotDownloadedError,
    ModelRegistryService,
)
from assistant.inference.server import app as inference_app
from assistant.inference.transcription import (
    SherpaTransducerTranscriber,
    _validate_sherpa_tokens_file,
    tokens_and_timestamps_to_words,
)
from assistant.inference.transcription_service import TranscriptionService
from assistant.inference.transcription_types import TranscriptionResult, WordTimestamp
from assistant.model_configs import ASR_MODEL_SPECS


def _make_stub_downloader(
    *,
    block_on_file: str | None = None,
    started_evt: threading.Event | None = None,
    release_evt: threading.Event | None = None,
):
    def _download(repo_id, filename, dest_path: Path, cancel_event, on_bytes):
        del repo_id
        payload = f"weights:{filename}".encode("utf-8") * 64
        on_bytes(0, len(payload))
        if block_on_file == filename:
            if started_evt is not None:
                started_evt.set()
            while not cancel_event.is_set():
                if release_evt is not None and release_evt.is_set():
                    break
                time.sleep(0.01)
            if cancel_event.is_set():
                from assistant.inference.model_registry import _DownloadCancelled

                raise _DownloadCancelled()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(payload)
        on_bytes(len(payload), None)

    return _download


def test_asr_registry_download_cancel_checksum_fallback_and_symlink_safety(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    state_file = tmp_path / "state" / "inference_state.json"
    started = threading.Event()

    # 1. Fresh registry starts with undownloaded models and rejects activation
    reg = ModelRegistryService(
        models_dir=models_dir,
        state_file=state_file,
        file_downloader=_make_stub_downloader(
            block_on_file="encoder.int8.onnx", started_evt=started
        ),
        file_sizes_fetcher=lambda _repo, _files: {},
        verify_checksums=False,
    )
    assert reg.get_active_model("asr") is None
    with pytest.raises(ModelNotDownloadedError):
        reg.set_active_model("asr", "transcribepsy2-0.6b-int8")

    # 2. Starting a download reports 'downloading', and cancelling cleans private staging dirs
    entry = reg.start_download("transcribepsy2-0.6b-int8")
    assert entry["download_state"] == "downloading"
    assert started.wait(timeout=3.0)
    reg.cancel_download("transcribepsy2-0.6b-int8")
    asyncio.run(reg.wait_for_download("transcribepsy2-0.6b-int8", timeout=5.0))
    assert (
        reg.get_model_status("transcribepsy2-0.6b-int8")["download_state"]
        == "not_downloaded"
    )
    assert not list(models_dir.glob(".transcribepsy2-0.6b-int8.dl.*"))

    # 3. Checksum verification rejects corrupt downloads before publishing
    strict_reg = ModelRegistryService(
        models_dir=models_dir,
        state_file=state_file,
        file_downloader=_make_stub_downloader(),
        file_sizes_fetcher=lambda _repo, _files: {},
        verify_checksums=True,
    )
    strict_reg.start_download("transcribepsy2-0.6b-int8")
    asyncio.run(strict_reg.wait_for_download("transcribepsy2-0.6b-int8", timeout=5.0))
    err_status = strict_reg.get_model_status("transcribepsy2-0.6b-int8")
    assert err_status["download_state"] == "error"
    assert "Checksum mismatch" in err_status["download_error"]

    # 4. Provisioning default Parakeet after startup is picked up when no explicit unload exists
    external_target = tmp_path / "handy_parakeet"
    external_target.mkdir()
    for fname in ASR_MODEL_SPECS["parakeet-tdt-0.6b-v3-int8"]["files"]:
        (external_target / fname).write_bytes(b"real-handy-file")
    (models_dir / "parakeet-tdt-0.6b-v3-int8").symlink_to(external_target)
    assert reg.get_active_model("asr") == "parakeet-tdt-0.6b-v3-int8"

    # Explicit unload persists None and disables the automatic fallback
    reg.set_active_model("asr", None)
    assert reg.get_active_model("asr") is None

    # 5. Symlinked cache is unlinked without wiping the external target directory
    reg.delete_model("parakeet-tdt-0.6b-v3-int8")
    assert not (models_dir / "parakeet-tdt-0.6b-v3-int8").exists()
    assert (external_target / "vocab.txt").is_file()

    # 6. Full download succeeds, persists active selection across restarts, blocks non-force delete
    reg._file_downloader = _make_stub_downloader()
    reg.start_download("transcribepsy2-0.6b-int8")
    asyncio.run(reg.wait_for_download("transcribepsy2-0.6b-int8", timeout=5.0))
    status = reg.get_model_status("transcribepsy2-0.6b-int8")
    assert status["download_state"] == "downloaded"
    assert status["disk_size_bytes"] > 0

    reg.set_active_model("asr", "transcribepsy2-0.6b-int8")
    reloaded = ModelRegistryService(
        models_dir=models_dir,
        state_file=state_file,
        file_downloader=_make_stub_downloader(),
        file_sizes_fetcher=lambda _repo, _files: {},
        verify_checksums=False,
    )
    assert reloaded.get_active_model("asr") == "transcribepsy2-0.6b-int8"
    with pytest.raises(ModelConflictError):
        reloaded.delete_model("transcribepsy2-0.6b-int8")
    reloaded.delete_model("transcribepsy2-0.6b-int8", force=True)
    assert reloaded.get_active_model("asr") is None


def test_sherpa_transducer_validation_clamping_and_text_preservation(
    tmp_path: Path,
) -> None:
    # 1. Pre-validation catches malformed tokens.txt before sherpa-onnx C++ can _Exit
    bad_tokens = tmp_path / "tokens.txt"
    bad_tokens.write_text("not_a_valid_line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed tokens.txt"):
        _validate_sherpa_tokens_file(bad_tokens)

    # 2. Endpoints straddling prepended silence or trailing pad clamp cleanly to [0, max_duration]
    words = tokens_and_timestamps_to_words(
        tokens=["<|startoftranscript|>", " Здра", "вей", "▁svyat", "<blk>", " pad"],
        timestamps=[0.5, 0.90, 1.15, 1.30, 1.45, 1.80],
        durations=[0.0, 0.20, 0.10, 0.40, 0.0, 0.10],
        offset_s=1.0,
        max_duration_s=0.50,
    )
    assert [w.word for w in words] == ["Здравей", "svyat"]
    assert words[0].start == pytest.approx(0.0)
    assert words[0].end == pytest.approx(0.25)
    assert words[1].start == pytest.approx(0.30)
    assert words[1].end == pytest.approx(0.50)

    # 3. SherpaTransducerTranscriber resamples, pads, and preserves full recognizer text even
    # when timestamp coverage is incomplete
    captured: dict = {}

    class _FakeStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(
                text="Здравей свят untimed",
                tokens=[" Здра", "вей", " свят", " untimed"],
                timestamps=[1.10, 1.30],  # partial timestamps
                durations=[0.10, 0.10],
            )

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            captured["sr"] = sr
            captured["len"] = len(samples)

    class _FakeRecognizer:
        def create_stream(self) -> _FakeStream:
            return _FakeStream()

        def decode_stream(self, stream: _FakeStream) -> None:
            captured["decoded"] = True

    transcriber = SherpaTransducerTranscriber(
        model_dir=Path("/nonexistent"),
        device="cpu",
        recognizer=_FakeRecognizer(),
    )
    # 0.5s clip at 8kHz -> resamples to 16kHz, prepends 1.0s + pads to 3.0s = 4.0s (64000 samples)
    result = transcriber.transcribe(np.zeros(4000, dtype=np.float32), sample_rate=8000)
    assert captured["sr"] == 16000
    assert captured["len"] == 64000
    assert captured["decoded"] is True
    assert result.text == "Здравей свят untimed"
    assert [w.word for w in result.words] == ["Здравей"]
    assert result.words[0].start == pytest.approx(0.10)


def test_inference_server_asr_models_lifecycle_and_active_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dir = tmp_path / "models"
    state_file = tmp_path / "inference_state.json"

    class _StubTranscriber:
        def __init__(self, model_key: str, model_dir: Path) -> None:
            self.model_key = model_key
            self.model_dir = model_dir

        def transcribe(
            self, audio: np.ndarray, sample_rate: int = 16000
        ) -> TranscriptionResult:
            del audio, sample_rate
            return TranscriptionResult(
                text=f"from:{self.model_key}",
                words=[
                    WordTimestamp(word=f"from:{self.model_key}", start=0.0, end=0.5)
                ],
            )

    audio_b64 = base64.b64encode(np.zeros(1600, dtype=np.float32).tobytes()).decode(
        "ascii"
    )

    with TestClient(inference_app) as client:
        registry = ModelRegistryService(
            models_dir=models_dir,
            state_file=state_file,
            file_downloader=_make_stub_downloader(),
            file_sizes_fetcher=lambda _repo, _files: {},
            verify_checksums=False,
        )
        svc = TranscriptionService(device="cpu", registry=registry)
        monkeypatch.setattr(
            svc,
            "_build_transcriber",
            lambda model_type, dir_path: _StubTranscriber(model_type, dir_path),
        )
        inference_app.state.model_registry = registry
        inference_app.state.transcription_service = svc

        # 1. Listing ASR models shows both entries not downloaded
        resp = client.get("/models", params={"task": "asr"})
        assert resp.status_code == 200
        body = resp.json()
        keys = [m["key"] for m in body["models"]]
        assert keys == ["parakeet-tdt-0.6b-v3-int8", "transcribepsy2-0.6b-int8"]
        assert all(m["download_state"] == "not_downloaded" for m in body["models"])

        # 2. Activating an undownloaded model is rejected with 409, and /transcribe errors cleanly
        act_fail = client.post(
            "/tasks/asr/active", json={"model_key": "transcribepsy2-0.6b-int8"}
        )
        assert act_fail.status_code == 409
        tr_fail = client.post("/transcribe", json={"audio_b64": audio_b64})
        assert tr_fail.status_code == 200
        assert tr_fail.json()["status"] == "error"

        # 3. Downloading completes, then activating loads the model and routes default /transcribe
        dl = client.post("/models/transcribepsy2-0.6b-int8/download")
        assert dl.status_code in (200, 202)
        asyncio.run(registry.wait_for_download("transcribepsy2-0.6b-int8", timeout=5.0))

        act = client.post(
            "/tasks/asr/active", json={"model_key": "transcribepsy2-0.6b-int8"}
        )
        assert act.status_code == 200
        assert act.json()["asr"]["active_model"] == "transcribepsy2-0.6b-int8"
        assert act.json()["asr"]["state"] == "loaded"

        st = client.get("/status").json()
        assert st["asr"]["active_model"] == "transcribepsy2-0.6b-int8"

        tr = client.post("/transcribe", json={"audio_b64": audio_b64})
        assert tr.status_code == 200
        assert tr.json()["status"] == "success"
        assert tr.json()["text"] == "from:transcribepsy2-0.6b-int8"

        # 4. Active model cannot be deleted until unloaded, then deletion succeeds
        assert client.delete("/models/transcribepsy2-0.6b-int8").status_code == 409
        assert (
            client.post("/tasks/asr/active", json={"model_key": None}).status_code
            == 200
        )
        assert client.delete("/models/transcribepsy2-0.6b-int8").status_code == 200
        after = client.get("/models", params={"task": "asr"}).json()
        psy = next(m for m in after["models"] if m["key"] == "transcribepsy2-0.6b-int8")
        assert psy["download_state"] == "not_downloaded"
        assert psy["active"] is False

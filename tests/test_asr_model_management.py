"""Workflow tests for ASR model registry, split-ONNX TDT transcriber, and /models REST API."""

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
    ParakeetTranscriber,
    SplitParakeetTranscriber,
    load_nemo_tokens_table,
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
    recorded_sources: dict[str, str] | None = None,
):
    def _download(repo_id, filename, dest_path: Path, cancel_event, on_bytes):
        if recorded_sources is not None:
            recorded_sources[filename] = repo_id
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

    # 6. Full download fetches nemo128.onnx from its override repo, persists active, blocks delete
    recorded_sources: dict[str, str] = {}
    reg._file_downloader = _make_stub_downloader(recorded_sources=recorded_sources)
    reg.start_download("transcribepsy2-0.6b-int8")
    asyncio.run(reg.wait_for_download("transcribepsy2-0.6b-int8", timeout=5.0))
    status = reg.get_model_status("transcribepsy2-0.6b-int8")
    assert status["download_state"] == "downloaded"
    assert status["disk_size_bytes"] > 0
    assert recorded_sources["nemo128.onnx"] == "istupakov/parakeet-tdt-0.6b-v3-onnx"
    assert (
        recorded_sources["encoder.int8.onnx"]
        == "mujoosmanovic/sherpa-onnx-transcribepsy2-0.6b-int8"
    )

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


def test_split_parakeet_onnx_tdt_decode_clamping_and_tokens_validation(
    tmp_path: Path,
) -> None:
    # 1. Malformed tokens.txt raises ValueError cleanly
    bad_tokens = tmp_path / "tokens.txt"
    bad_tokens.write_text("not_a_valid_line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed tokens.txt"):
        load_nemo_tokens_table(bad_tokens)

    # 2. Endpoints straddling prepended silence or trailing pad clamp cleanly to [0, max_duration]
    words = tokens_and_timestamps_to_words(
        tokens=["<|startoftranscript|>", "▁Здра", "вей", "▁svyat", "<blk>", "▁pad"],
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

    # 3. SplitParakeetTranscriber runs pure-ORT preprocessor -> encoder -> split decoder+joiner TDT
    vocab = ["<unk>", "▁Здра", "вей", "▁свят", "<blk>"]
    blank_id = 4
    vocab_size = len(vocab)
    num_durations = 5

    captured: dict = {"decoder_tokens": [], "joiner_calls": 0}

    class _FakePreprocessor:
        def run(self, _out, inputs):
            wav = inputs["waveforms"]
            captured["padded_samples"] = wav.shape[1]
            # 25 encoder frames after 8x subsampling
            return (
                np.zeros((1, 128, 200), dtype=np.float32),
                np.array([200], dtype=np.int64),
            )

    class _FakeEncoder:
        def get_inputs(self):
            return [
                SimpleNamespace(name="audio_signal"),
                SimpleNamespace(name="length"),
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="outputs"),
                SimpleNamespace(name="encoded_lengths"),
            ]

        def get_modelmeta(self):
            return SimpleNamespace(
                custom_metadata_map={
                    "subsampling_factor": "8",
                    "pred_rnn_layers": "2",
                    "pred_hidden": "4",
                }
            )

        def run(self, _out, _inputs):
            # Encode frame index into slot [0, 0, f] so the stub joiner knows which frame it sees.
            enc = np.zeros((1, 16, 25), dtype=np.float32)
            for f in range(25):
                enc[0, 0, f] = float(f)
            return enc, np.array([25], dtype=np.int64)

    class _FakeDecoder:
        def get_inputs(self):
            return [
                SimpleNamespace(name="targets"),
                SimpleNamespace(name="target_length"),
                SimpleNamespace(name="states.1"),
                SimpleNamespace(name="onnx::Slice_3"),
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="outputs"),
                SimpleNamespace(name="prednet_lengths"),
                SimpleNamespace(name="states"),
                SimpleNamespace(name="162"),
            ]

        def run(self, _out, inputs):
            tok = int(inputs["targets"][0, 0])
            captured["decoder_tokens"].append(tok)
            dec_out = np.full((1, 4, 1), float(tok), dtype=np.float32)
            return (
                dec_out,
                np.array([1], dtype=np.int32),
                inputs["states.1"],
                inputs["onnx::Slice_3"],
            )

    # Frame step = 8 * 160 / 16000 = 0.08s; prepended silence = 1.0s (frame 12.5).
    # At frame 14 (1.12s -> 0.12s): emit "▁Здра" with dur=0, then same frame emit "вей" with dur=2 -> frame 16
    # At frame 16 (1.28s -> 0.28s): emit "▁свят" with dur=2 -> frame 18; rest blanks.
    class _FakeJoiner:
        def get_inputs(self):
            return [
                SimpleNamespace(name="encoder_outputs"),
                SimpleNamespace(name="decoder_outputs"),
            ]

        def get_outputs(self):
            return [SimpleNamespace(name="outputs")]

        def run(self, _out, inputs):
            captured["joiner_calls"] += 1
            frame = int(round(float(inputs["encoder_outputs"][0, 0, 0])))
            last_tok = int(round(float(inputs["decoder_outputs"][0, 0, 0])))
            logits = np.full(
                (1, 1, 1, vocab_size + num_durations), -10.0, dtype=np.float32
            )
            if frame == 14 and last_tok == blank_id:
                logits[0, 0, 0, 1] = 10.0  # "▁Здра"
                logits[0, 0, 0, vocab_size + 0] = 10.0  # duration 0 (stay on frame 14)
            elif frame == 14 and last_tok == 1:
                logits[0, 0, 0, 2] = 10.0  # "вей"
                logits[0, 0, 0, vocab_size + 2] = 10.0  # advance 2 frames -> 16
            elif frame == 16 and last_tok == 2:
                logits[0, 0, 0, 3] = 10.0  # "▁свят"
                logits[0, 0, 0, vocab_size + 2] = 10.0  # advance 2 frames -> 18
            else:
                logits[0, 0, 0, blank_id] = 10.0
                logits[0, 0, 0, vocab_size + 1] = 10.0
            return (logits,)

    transcriber = SplitParakeetTranscriber(
        model_dir=tmp_path,
        device="cpu",
        preprocessor=_FakePreprocessor(),
        encoder=_FakeEncoder(),
        decoder=_FakeDecoder(),
        joiner=_FakeJoiner(),
        vocab=vocab,
        blank_id=blank_id,
    )
    # 0.5s clip at 8kHz -> resamples to 16kHz, prepends 1.0s + pads to 3.0s = 4.0s (64000 samples)
    result = transcriber.transcribe(np.zeros(4000, dtype=np.float32), sample_rate=8000)
    assert captured["padded_samples"] == 64000
    # Decoder only ran once on init (<blk>) + 3 times on emitted tokens (never on blank frames!)
    assert captured["decoder_tokens"] == [blank_id, 1, 2, 3]
    assert result.text == "Здравей свят"
    assert [w.word for w in result.words] == ["Здравей", "свят"]
    assert result.words[0].start == pytest.approx(0.12)
    assert result.words[0].end == pytest.approx(0.28)
    assert result.words[1].start == pytest.approx(0.28)
    assert result.words[1].end == pytest.approx(0.44)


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


def test_tdt_greedy_decode_terminates_on_zero_duration_and_nan_logits(
    tmp_path: Path,
) -> None:
    """Regression: emitting max_tokens_per_frame with duration=0 (or NaN logits) must advance frame_idx."""
    # 1. ParakeetTranscriber (fused decoder_joint) with all-NaN logits
    parakeet = object.__new__(ParakeetTranscriber)
    fused_calls = 0

    class _NanDecoderJoint:
        def run(self, _out, inputs):
            nonlocal fused_calls
            fused_calls += 1
            nan_logits = np.full(
                (
                    1,
                    1,
                    1,
                    ParakeetTranscriber.VOCAB_SIZE + ParakeetTranscriber.NUM_DURATIONS,
                ),
                np.nan,
                dtype=np.float32,
            )
            return (
                nan_logits,
                None,
                inputs["input_states_1"],
                inputs["input_states_2"],
            )

    parakeet.decoder_joint = _NanDecoderJoint()
    enc_out = np.zeros((1, 16, 4), dtype=np.float32)
    enc_lens = np.array([4], dtype=np.int64)
    tokens, frame_indices = parakeet._tdt_greedy_decode(enc_out, enc_lens)
    assert fused_calls == 4 * 10
    assert len(tokens) == 4 * 10
    assert frame_indices == [f for f in range(4) for _ in range(10)]

    # 2. SplitParakeetTranscriber with constant non-blank + duration=0 (and NaN logits)
    vocab = ["<unk>", "▁hi", "<blk>"]
    blank_id = 2
    split_calls = 0

    class _DummyEncoder:
        def get_inputs(self):
            return [
                SimpleNamespace(name="audio_signal"),
                SimpleNamespace(name="length"),
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="outputs"),
                SimpleNamespace(name="encoded_lengths"),
            ]

        def get_modelmeta(self):
            return SimpleNamespace(
                custom_metadata_map={
                    "subsampling_factor": "8",
                    "pred_rnn_layers": "2",
                    "pred_hidden": "4",
                }
            )

    class _DummyDecoder:
        def get_inputs(self):
            return [
                SimpleNamespace(name="targets"),
                SimpleNamespace(name="target_length"),
                SimpleNamespace(name="s0"),
                SimpleNamespace(name="s1"),
            ]

        def get_outputs(self):
            return [
                SimpleNamespace(name="outputs"),
                SimpleNamespace(name="prednet_lengths"),
                SimpleNamespace(name="next_s0"),
                SimpleNamespace(name="next_s1"),
            ]

        def run(self, _out, inputs):
            return (
                np.zeros((1, 4, 1), dtype=np.float32),
                np.array([1], dtype=np.int32),
                inputs["s0"],
                inputs["s1"],
            )

    class _NanJoiner:
        def get_inputs(self):
            return [
                SimpleNamespace(name="encoder_outputs"),
                SimpleNamespace(name="decoder_outputs"),
            ]

        def get_outputs(self):
            return [SimpleNamespace(name="outputs")]

        def run(self, _out, _inputs):
            nonlocal split_calls
            split_calls += 1
            return (np.full((1, 1, 1, len(vocab) + 5), np.nan, dtype=np.float32),)

    split = SplitParakeetTranscriber(
        model_dir=tmp_path,
        device="cpu",
        preprocessor=SimpleNamespace(),
        encoder=_DummyEncoder(),
        decoder=_DummyDecoder(),
        joiner=_NanJoiner(),
        vocab=vocab,
        blank_id=blank_id,
    )
    toks, f_idx, f_durs = split._tdt_greedy_decode(enc_out, enc_lens)
    assert split_calls == 4 * 10
    assert len(toks) == 4 * 10
    assert f_idx == [f for f in range(4) for _ in range(10)]
    assert f_durs == [0] * (4 * 10)


def test_transcribe_endpoint_rejects_malformed_and_non_finite_audio(
    tmp_path: Path,
) -> None:
    svc = TranscriptionService(device="cpu")
    with pytest.raises(ValueError, match="non-finite"):
        svc.transcribe_chunk(np.array([0.0, np.nan, 0.1], dtype=np.float32))
    with pytest.raises(ValueError, match="sample_rate"):
        svc.transcribe_chunk(np.zeros(160, dtype=np.float32), sample_rate=0)

    with TestClient(inference_app) as client:
        # 1. Byte length not divisible by 4 (e.g. odd int16 sample count)
        bad_len_b64 = base64.b64encode(b"\x00\x01\x02").decode("ascii")
        r1 = client.post("/transcribe", json={"audio_b64": bad_len_b64})
        assert r1.status_code == 400
        assert r1.json()["status"] == "error"
        assert "multiple of 4" in r1.json()["error_message"]

        # 2. Non-finite float32 payload (e.g. NaN/Inf or int16 bytes mis-sent as float32)
        nan_audio = np.array([0.0, np.nan, np.inf, -0.5], dtype=np.float32)
        nan_b64 = base64.b64encode(nan_audio.tobytes()).decode("ascii")
        r2 = client.post("/transcribe", json={"audio_b64": nan_b64})
        assert r2.status_code == 400
        assert r2.json()["status"] == "error"
        assert "NaN or Inf" in r2.json()["error_message"]

        # 3. Non-positive sample rate
        ok_b64 = base64.b64encode(np.zeros(160, dtype=np.float32).tobytes()).decode(
            "ascii"
        )
        r3 = client.post("/transcribe", json={"audio_b64": ok_b64, "sample_rate": 0})
        assert r3.status_code == 400
        assert r3.json()["status"] == "error"
        assert "sample_rate" in r3.json()["error_message"]

        # 4. Invalid base64
        r4 = client.post("/transcribe", json={"audio_b64": "!!!not-base64!!!"})
        assert r4.status_code == 400
        assert r4.json()["status"] == "error"


def test_model_registry_migrates_legacy_vii_assistant_models_and_state(
    tmp_path: Path,
) -> None:
    """Models & state cached under legacy ~/.cache/vii-assistant migrate to ~/.cache/vii."""
    import json

    legacy_models = tmp_path / "legacy_cache" / "models"
    new_models = tmp_path / "new_cache" / "models"
    legacy_state = tmp_path / "legacy_cfg" / "inference_state.json"
    new_state = tmp_path / "new_cfg" / "inference_state.json"

    # Populate a regular downloaded model dir, a symlinked model dir, a TTS cache dir, and a dotfile staging dir
    psy_dir = legacy_models / "transcribepsy2-0.6b-int8"
    psy_dir.mkdir(parents=True)
    for fname in ASR_MODEL_SPECS["transcribepsy2-0.6b-int8"]["files"]:
        (psy_dir / fname).write_bytes(b"weights-data")

    external_parakeet = tmp_path / "external_parakeet"
    external_parakeet.mkdir()
    for fname in ASR_MODEL_SPECS["parakeet-tdt-0.6b-v3-int8"]["files"]:
        (external_parakeet / fname).write_bytes(b"parakeet-data")
    (legacy_models / "parakeet-tdt-0.6b-v3-int8").symlink_to(external_parakeet)

    (legacy_models / "pocket-tts-onnx").mkdir()
    (legacy_models / "pocket-tts-onnx" / "manifest.json").write_text("{}")
    (legacy_models / ".stale.dl.tmp").mkdir()

    legacy_state.parent.mkdir(parents=True)
    legacy_state.write_text(
        json.dumps({"active": {"asr": "transcribepsy2-0.6b-int8"}}),
        encoding="utf-8",
    )

    reg = ModelRegistryService(
        models_dir=new_models,
        state_file=new_state,
        legacy_models_dir=legacy_models,
        legacy_state_file=legacy_state,
        file_downloader=_make_stub_downloader(),
        file_sizes_fetcher=lambda _repo, _files: {},
        verify_checksums=False,
    )

    assert reg.is_downloaded("transcribepsy2-0.6b-int8")
    assert reg.is_downloaded("parakeet-tdt-0.6b-v3-int8")
    assert (new_models / "parakeet-tdt-0.6b-v3-int8").is_symlink()
    assert (new_models / "pocket-tts-onnx" / "manifest.json").is_file()
    assert not (new_models / ".stale.dl.tmp").exists()
    assert reg.get_active_model("asr") == "transcribepsy2-0.6b-int8"
    assert new_state.is_file()
    assert json.loads(new_state.read_text(encoding="utf-8")) == {
        "active": {"asr": "transcribepsy2-0.6b-int8"}
    }

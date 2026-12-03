"""Workflow tests for phone audio-channel STT (PcmChunker, PhoneDictationService, WS routes)."""

from __future__ import annotations

import asyncio
import base64
import threading
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from assistant.agents.dictation import PhoneDictationService
from assistant.agents.service import AgentSessionService
from assistant.facade import vii
from assistant.server import routes
from assistant.services.spectrum_meter import SpectrumMeter
from assistant.services.transcription_lock import TranscriptionLock


class FakeInferenceClient:
    """Stub /transcribe client returning deterministic chunk transcripts with word timestamps."""

    def __init__(self, *, delay_s: float = 0.0) -> None:
        self.calls: list[int] = []
        self.delay_s = delay_s
        self.started_event = threading.Event()
        self.cancelled_count = 0

    async def transcribe(
        self, audio_b64: str, sample_rate: int = 16000, client=None, **_kwargs
    ) -> dict:
        raw = base64.b64decode(audio_b64)
        samples = len(raw) // 4  # float32
        idx = len(self.calls) + 1
        self.calls.append(samples)
        self.started_event.set()
        try:
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            self.cancelled_count += 1
            raise

        # 3-chunk timeline with 1.0s chunk step and 0.25s overlap:
        # Chunk 1: [0.00, 1.00] -> "alpha beta gamma"
        # Chunk 2: [0.75, 2.00] -> "beta gamma delta epsilon" (1.25s long!)
        # Chunk 3: [1.75, 2.50] -> "delta epsilon zeta" (verifies 3rd chunk overlap uses true end 2.00, not 0.75+1.00=1.75)
        if idx == 1:
            words = [
                {"word": "alpha", "start": 0.10, "end": 0.30},
                {"word": "beta", "start": 0.78, "end": 0.88},
                {"word": "gamma", "start": 0.90, "end": 0.98},
            ]
        elif idx == 2:
            words = [
                {"word": "beta", "start": 0.02, "end": 0.12},
                {"word": "gamma", "start": 0.14, "end": 0.23},
                {"word": "delta", "start": 1.02, "end": 1.12},
                {"word": "epsilon", "start": 1.14, "end": 1.22},
            ]
        else:
            words = [
                {"word": "delta", "start": 0.03, "end": 0.13},
                {"word": "epsilon", "start": 0.15, "end": 0.23},
                {"word": "zeta", "start": 0.35, "end": 0.50},
            ]
        return {
            "status": "success",
            "text": " ".join(w["word"] for w in words),
            "words": words,
        }


def _pcm_seconds(seconds: float) -> bytes:
    return np.zeros(int(16000 * seconds), dtype="<i2").tobytes()


def test_phone_dictation_ws_workflow_3chunk_stitching_stream_isolation_and_disconnect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lock = TranscriptionLock()
    fake_client = FakeInferenceClient()
    # Pre-existing desktop recording must never be pruned by phone recording rotation.
    desktop_wav = tmp_path / "recording_20260101_000000.wav"
    desktop_wav.write_bytes(b"desktop")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service = AgentSessionService()
        dictation = PhoneDictationService(
            fake_client,  # type: ignore[arg-type]
            lock=lock,
            tail_drain_s=0.0,
            audio_wait_s=0.05,
            chunk_duration_s=1.0,
            overlap_duration_s=0.25,
            recordings_dir=tmp_path,
            max_saved_recordings=1,
        )
        monkeypatch.setattr(vii, "_agent_sessions", service)
        monkeypatch.setattr(vii, "_phone_dictation", dictation)
        monkeypatch.setattr(routes, "PAGE_TOKEN", "secret")
        yield
        dictation.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(routes.router)

    with TestClient(app) as client:
        # Bad token on /ws/call-audio is rejected with 4401.
        with pytest.raises(WebSocketDisconnect) as bad_exc:
            with client.websocket_connect(
                "/ws/call-audio", subprotocols=["vii-token", "wrong"]
            ):
                pass
        assert bad_exc.value.code == 4401

        with client.websocket_connect(
            "/ws/agent-rpc", subprotocols=["vii-token", "secret"]
        ) as rpc_ws:
            # Starting dictation before /ws/call-audio attaches returns audio_unavailable and releases lock.
            rpc_ws.send_json({"id": "1", "method": "dictation.start", "params": {}})
            resp = rpc_ws.receive_json()
            assert resp["error"]["code"] == "audio_unavailable"
            assert lock.owner is None

            # Desktop lock contention returns busy cleanly.
            assert lock.acquire("desktop") is True
            rpc_ws.send_json({"id": "2", "method": "dictation.start", "params": {}})
            assert rpc_ws.receive_json()["error"]["code"] == "busy"
            lock.release("desktop")

            # Attach /ws/call-audio, start dictation, stream 2.5s (3 chunks across 2 overlap boundaries).
            with client.websocket_connect(
                "/ws/call-audio", subprotocols=["vii-token", "secret"]
            ) as audio_ws:
                rpc_ws.send_json({"id": "3", "method": "dictation.start", "params": {}})
                dict_id = rpc_ws.receive_json()["result"]["dictation_id"]
                assert lock.owner == "phone"

                # Split PCM across an odd byte boundary to exercise PcmChunker byte alignment.
                pcm = _pcm_seconds(2.5)
                audio_ws.send_bytes(pcm[:1001])
                audio_ws.send_bytes(pcm[1001:])

                # Chunks 1 and 2 emit incremental dictation.text pushes.
                push1 = rpc_ws.receive_json()
                assert push1["event"] == "dictation.text"
                assert push1["params"]["text"] == "alpha beta gamma"
                push2 = rpc_ws.receive_json()
                assert push2["event"] == "dictation.text"
                assert push2["params"]["text"] == "alpha beta gamma delta epsilon"

                # Finishing flushes chunk 3 and stitches cleanly across chunk 2's true end (2.0s).
                rpc_ws.send_json(
                    {
                        "id": "4",
                        "method": "dictation.finish",
                        "params": {"dictation_id": dict_id},
                    }
                )
                finished = rpc_ws.receive_json()
                assert finished["id"] == "4"
                assert (
                    finished["result"]["text"] == "alpha beta gamma delta epsilon zeta"
                )
                assert lock.owner is None

                # Phone audio was saved as a valid 16 kHz mono WAV under phone_recording_*.wav.
                saved_phone = sorted(tmp_path.glob("phone_recording_*.wav"))
                assert len(saved_phone) == 1
                with wave.open(str(saved_phone[0]), "rb") as wf:
                    assert wf.getnchannels() == 1
                    assert wf.getsampwidth() == 2
                    assert wf.getframerate() == 16000
                    assert wf.getnframes() == int(16000 * 2.5)
                assert desktop_wav.exists()

                # Finishing with 0 bytes received reports no_audio and drops the empty WAV file.
                rpc_ws.send_json({"id": "5", "method": "dictation.start", "params": {}})
                empty_id = rpc_ws.receive_json()["result"]["dictation_id"]
                rpc_ws.send_json(
                    {
                        "id": "6",
                        "method": "dictation.finish",
                        "params": {"dictation_id": empty_id},
                    }
                )
                assert rpc_ws.receive_json()["error"]["code"] == "no_audio"
                assert lock.owner is None
                assert len(list(tmp_path.glob("phone_recording_*.wav"))) == 1

                # Dropping the bound /ws/call-audio mid-dictation pushes dictation.error and frees lock.
                rpc_ws.send_json({"id": "7", "method": "dictation.start", "params": {}})
                drop_id = rpc_ws.receive_json()["result"]["dictation_id"]
                assert lock.owner == "phone"

            # Exiting audio_ws detaches the bound stream.
            err_push = rpc_ws.receive_json()
            assert err_push["event"] == "dictation.error"
            assert err_push["params"]["dictation_id"] == drop_id
            assert lock.owner is None


def test_phone_dictation_cancel_and_disconnect_during_start_and_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = TranscriptionLock()
    slow_client = FakeInferenceClient(delay_s=5.0)
    holder: dict[str, PhoneDictationService] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service = AgentSessionService()
        dictation = PhoneDictationService(
            slow_client,  # type: ignore[arg-type]
            lock=lock,
            tail_drain_s=0.15,
            audio_wait_s=5.0,
        )
        holder["dictation"] = dictation
        monkeypatch.setattr(vii, "_agent_sessions", service)
        monkeypatch.setattr(vii, "_phone_dictation", dictation)
        monkeypatch.setattr(routes, "PAGE_TOKEN", "secret")
        yield
        dictation.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(routes.router)

    with TestClient(app) as client:
        # 1. Disconnecting /ws/agent-rpc while dictation.start is waiting for audio must release lock.
        with client.websocket_connect(
            "/ws/agent-rpc", subprotocols=["vii-token", "secret"]
        ) as rpc_ws:
            rpc_ws.send_json({"id": "s1", "method": "dictation.start", "params": {}})
        assert lock.owner is None

        # 2. Disconnecting /ws/agent-rpc during finish's tail drain must cancel worker and release lock.
        with client.websocket_connect(
            "/ws/call-audio", subprotocols=["vii-token", "secret"]
        ) as audio_ws:
            with client.websocket_connect(
                "/ws/agent-rpc", subprotocols=["vii-token", "secret"]
            ) as rpc_ws:
                rpc_ws.send_json(
                    {"id": "d1", "method": "dictation.start", "params": {}}
                )
                dict_id = rpc_ws.receive_json()["result"]["dictation_id"]
                audio_ws.send_bytes(_pcm_seconds(0.3))
                rpc_ws.send_json(
                    {
                        "id": "d2",
                        "method": "dictation.finish",
                        "params": {"dictation_id": dict_id},
                    }
                )
            assert lock.owner is None
            assert holder["dictation"]._active is None

            # 3. Concurrent dictation.cancel interrupts actual in-flight inference after entry.
            with client.websocket_connect(
                "/ws/agent-rpc", subprotocols=["vii-token", "secret"]
            ) as rpc_ws:
                holder["dictation"]._tail_drain_s = 0.0
                rpc_ws.send_json(
                    {"id": "c1", "method": "dictation.start", "params": {}}
                )
                dict_id2 = rpc_ws.receive_json()["result"]["dictation_id"]
                audio_ws.send_bytes(_pcm_seconds(0.3))
                rpc_ws.send_json(
                    {
                        "id": "c2",
                        "method": "dictation.finish",
                        "params": {"dictation_id": dict_id2},
                    }
                )
                assert slow_client.started_event.wait(
                    timeout=2.0
                ), "inference did not start"
                rpc_ws.send_json(
                    {
                        "id": "c3",
                        "method": "dictation.cancel",
                        "params": {"dictation_id": dict_id2},
                    }
                )
                msgs = [rpc_ws.receive_json(), rpc_ws.receive_json()]
                by_id = {m["id"]: m for m in msgs}
                assert by_id["c3"]["result"] == {"ok": True}
                assert by_id["c2"]["error"]["code"] == "cancelled"
                assert lock.owner is None
                assert slow_client.cancelled_count == 1


def test_spectrum_meter_drives_bars_from_40ms_phone_frames() -> None:
    meter = SpectrumMeter()
    # 440 Hz sine wave at 16 kHz, amplitude 8000 (well above RMS noise gate 300).
    t = np.arange(16000, dtype=np.float32) / 16000.0
    pcm = (np.sin(2 * np.pi * 440.0 * t) * 8000.0).astype("<i2").tobytes()

    # Feed in 40 ms (640-sample / 1280-byte) chunks matching callAudio.ts, plus an odd split.
    emitted: list[list[float]] = []
    frame_bytes = 640 * 2
    for offset in range(0, len(pcm), frame_bytes):
        chunk = pcm[offset : offset + frame_bytes]
        if offset == 0:
            # Exercise odd byte split across frames.
            assert meter.feed_pcm(chunk[:333]) is None
            res = meter.feed_pcm(chunk[333:])
        else:
            res = meter.feed_pcm(chunk)
        if res is not None:
            emitted.append(res)

    # 1 s of audio at 10 Hz emits 10 ticks; first 3 are warmup (None), remaining 7 are live.
    assert len(emitted) == 7
    assert all(len(bars) == 10 for bars in emitted)
    assert max(emitted[-1]) == pytest.approx(1.0)
    assert min(emitted[-1]) < 0.2

    # Silence returns flat zero bars.
    silence = np.zeros(1600, dtype="<i2").tobytes()
    assert meter.feed_pcm(silence) == [0.0] * 10

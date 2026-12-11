"""Workflow tests for VoiceReplyService, MCP `/mcp` endpoint, and voice prompt routing."""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sivkit.storage.blob_store import BlobStore

from assistant.actions.agents import sync_sessions
from assistant.agents.backend import SessionInfo
from assistant.agents.service import AgentSessionService
from assistant.agents.voice_replies import (
    SynthesizedChunk,
    SynthesizedSpeech,
    VoiceReplyService,
    WordTiming,
    pcm16_to_wav,
)
from assistant.facade import vii
from assistant.model.agent_control import VoiceReply
from assistant.server.desktop_server import create_desktop_app
from assistant.server.mcp_server import handle_mcp_rpc
from assistant.services.fcm_push import FcmPushError


class _FakeSynthesizer:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []

    async def synthesize(
        self, text: str, *, voice: str | None = None
    ) -> SynthesizedSpeech:
        del voice
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("kokoro offline")
        # Vary PCM bytes by text so identical speech deduplicates while distinct speech gets its own blob
        seed_bytes = text.encode("utf-8")[:16].ljust(16, b"\x00")
        pcm = seed_bytes * 300  # 100ms at 24 kHz (4800 bytes)
        wav_bytes = pcm16_to_wav(pcm, sample_rate=24000)
        words = [
            WordTiming(word=w, start_ms=i * 30, end_ms=(i + 1) * 30)
            for i, w in enumerate(text.split())
        ]
        return SynthesizedSpeech(
            audio_bytes=wav_bytes,
            mime="audio/wav",
            sample_rate=24000,
            duration_ms=100,
            words=words,
        )


class _FakeFcmPush:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: list[dict[str, Any]] = []

    async def send_push(self, **kwargs: Any) -> dict[str, Any]:
        if self.fail:
            raise FcmPushError("no token")
        self.sent.append(kwargs)
        return {"ok": True}


class _FakeBackend:
    name = "t3"

    def __init__(self) -> None:
        self.prompts: list[tuple[str, str]] = []
        self.fail_next = False

    async def send_prompt(
        self,
        external_id: str,
        text: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        del attachments
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("transient send error")
        self.prompts.append((external_id, text))
        return "turn-1"


def _make_stack(
    tmp_path: Path,
    *,
    synth: _FakeSynthesizer | None = None,
    fcm: _FakeFcmPush | None = None,
    max_cached_replies: int = 40,
):
    service = AgentSessionService()
    backend = _FakeBackend()
    service.add_backend(backend, default=True)
    sync_sessions(
        service.store,
        "t3",
        [
            SessionInfo(
                external_id="thread-a",
                title="Refactor Auth",
                status="running",
                provider="copilot",
                working_directory="/tmp/repo",
                modified_at="2026-04-01T10:00:00Z",
            ),
            SessionInfo(
                external_id="thread-b",
                title="Fix Build",
                status="idle",
                provider="copilot",
                working_directory="/tmp/repo",
                modified_at="2026-04-01T09:00:00Z",
            ),
        ],
    )
    blobs = BlobStore(tmp_path / "blobs")
    voice_service = VoiceReplyService(
        service,
        blobs,
        synthesizer=synth if synth is not None else _FakeSynthesizer(),
        fcm_push=fcm,
        max_cached_replies=max_cached_replies,
    )

    def _prepare(sid: str, text: str, voice: bool, interrupted_tail: str | None):
        outgoing, pending_tail = voice_service.prepare_prompt_with_ack(
            sid, text, voice=voice, interrupted_tail=interrupted_tail
        )
        return outgoing, (
            lambda: voice_service.ack_prompt_sent(sid, pending_tail, voice=voice)
        )

    service.set_prompt_preprocessor(_prepare)
    return service, backend, blobs, voice_service


@pytest.mark.asyncio
async def test_voice_reply_live_vs_background_routing_and_caching(
    tmp_path: Path,
) -> None:
    fcm = _FakeFcmPush()
    service, _backend, blobs, voice_service = _make_stack(tmp_path, fcm=fcm)

    # 1. Phone is focused on thread-a -> live delivery, no FCM push, valid WAV cached
    voice_service.set_phone_focus("conn-1", "t3:thread-a", foreground=True)
    live_res = await voice_service.create_voice_reply(
        session_id="t3:thread-a",
        summary="Tests are passing.",
        speech="All twenty tests passed after the refactor.",
    )
    assert live_res["delivered"] == "live"
    assert live_res["cached_audio"] is True
    assert fcm.sent == []

    entity = service.store.find_one(id=live_res["reply_id"])
    assert isinstance(entity, VoiceReply)
    assert entity.session_id == "t3:thread-a"
    assert entity.status == "ready"
    assert entity.played is False
    blob_path = blobs.get_path(entity.audio_path)
    assert blob_path is not None and blob_path.is_file()
    with wave.open(io.BytesIO(blob_path.read_bytes()), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000

    # 2. Reply to thread-b while user views thread-a -> sends FCM alert carrying reply_id
    bg_res = await voice_service.create_voice_reply(
        session_id="thread-b",  # also verifies unique external_id resolution
        summary="Build failed on lint.",
        speech="The build hit one lint error in main.",
    )
    assert bg_res["session_id"] == "t3:thread-b"
    assert bg_res["delivered"] == "notified"
    assert len(fcm.sent) == 1
    assert fcm.sent[0]["session_id"] == "t3:thread-b"
    assert fcm.sent[0]["reply_id"] == bg_res["reply_id"]
    assert fcm.sent[0]["title"] == "Fix Build"

    # 3. Phone disconnects -> thread-a is no longer live -> next reply triggers FCM
    voice_service.on_connection_closed("conn-1")
    after_close = await voice_service.create_voice_reply(
        session_id="t3:thread-a",
        summary="Done.",
        speech="Finished.",
    )
    assert after_close["delivered"] == "notified"
    assert len(fcm.sent) == 2


@pytest.mark.asyncio
async def test_voice_prompt_header_and_interruption_context(tmp_path: Path) -> None:
    service, backend, _blobs, voice_service = _make_stack(tmp_path)

    # 1. Failed first voice send does NOT consume the full-header introduction; retry sends it
    backend.fail_next = True
    with pytest.raises(RuntimeError, match="transient send error"):
        await service.send_prompt(
            "t3:thread-a", "How are the tests looking?", voice=True
        )

    res = await service.handle_rpc(
        {
            "id": 1,
            "method": "send_prompt",
            "params": {
                "session_id": "t3:thread-a",
                "text": "How are the tests looking?",
                "voice": True,
            },
        }
    )
    assert res["result"] == {"turn_id": "turn-1"}
    ext_id, sent_text = backend.prompts[-1]
    assert ext_id == "thread-a"
    assert '[Vii voice call active | session_id="t3:thread-a"' in sent_text
    assert "vii_voice_reply" in sent_text
    assert sent_text.endswith("\n\nHow are the tests looking?")

    # 2. User interrupts playback mid-reply -> follow-up voice turn uses compact [Voice] + interrupt note
    created = await voice_service.create_voice_reply(
        session_id="t3:thread-a",
        summary="Long explanation.",
        speech="First we check auth then we check tokens.",
    )
    rpc_res = await voice_service.handle_rpc(
        {
            "id": 2,
            "method": "voice.report_interrupted",
            "params": {
                "session_id": "t3:thread-a",
                "reply_id": created["reply_id"],
                "position_ms": 40,
                "heard_tail": "First we check auth",
                "heard_char_offset": 19,
            },
        },
        conn_id="conn-1",
    )
    assert rpc_res == {"id": 2, "result": {"ok": True}}
    updated = service.store.find_one(id=created["reply_id"])
    assert isinstance(updated, VoiceReply)
    assert updated.played is True
    assert updated.heard_char_offset == 19

    await service.send_prompt("t3:thread-a", "Skip to tokens.", voice=True)
    _, interrupted_prompt = backend.prompts[-1]
    assert interrupted_prompt == (
        "[Voice]\n"
        '[Voice playback stopped after: "First we check auth"]\n\n'
        "Skip to tokens."
    )

    # 3. Subsequent voice turn without interruption uses a single-line [Voice] prefix
    await service.send_prompt("t3:thread-a", "Looks good.", voice=True)
    _, compact_voice_prompt = backend.prompts[-1]
    assert compact_voice_prompt == "[Voice] Looks good."

    # 4. Subsequent non-voice turn has no prefix and does not repeat consumed interruption note
    await service.send_prompt("t3:thread-a", "Thanks.", voice=False)
    _, plain_prompt = backend.prompts[-1]
    assert plain_prompt == "Thanks."

    # 5. Another session still receives its own full first-turn voice header
    await service.send_prompt("t3:thread-b", "Check build.", voice=True)
    ext_b, prompt_b = backend.prompts[-1]
    assert ext_b == "thread-b"
    assert '[Vii voice call active | session_id="t3:thread-b"' in prompt_b
    assert prompt_b.endswith("\n\nCheck build.")


@pytest.mark.asyncio
async def test_tts_failure_degrades_gracefully_and_lru_evicts_blobs(
    tmp_path: Path,
) -> None:
    # 1. Failing TTS still creates VoiceReply with audio_unavailable + pushes notification
    fcm = _FakeFcmPush()
    service, _backend, _blobs, failing_voice = _make_stack(
        tmp_path / "fail", synth=_FakeSynthesizer(fail=True), fcm=fcm
    )
    res = await failing_voice.create_voice_reply(
        session_id="t3:thread-a",
        summary="Heads up.",
        speech="TTS is down right now.",
    )
    assert res["cached_audio"] is False
    assert "kokoro offline" in res["audio_error"]
    assert res["delivered"] == "notified"
    entity = service.store.find_one(id=res["reply_id"])
    assert isinstance(entity, VoiceReply)
    assert entity.status == "audio_unavailable"

    # 2. LRU cache evicts oldest VoiceReply and preserves shared deduplicated blobs until last ref is gone
    svc2, _b2, blobs2, lru_voice = _make_stack(tmp_path / "lru", max_cached_replies=2)
    r1 = await lru_voice.create_voice_reply(
        session_id="t3:thread-a", summary="1", speech="identical"
    )
    r2 = await lru_voice.create_voice_reply(
        session_id="t3:thread-a", summary="2", speech="identical"
    )
    e1 = svc2.store.find_one(id=r1["reply_id"])
    e2 = svc2.store.find_one(id=r2["reply_id"])
    assert isinstance(e1, VoiceReply) and isinstance(e2, VoiceReply)
    assert e1.audio_path == e2.audio_path  # content-addressed dedup
    shared_path = blobs2.get_path(e1.audio_path)
    assert shared_path is not None and shared_path.is_file()

    # Evicting r1 must NOT delete shared_path while r2 still references it
    await lru_voice.create_voice_reply(
        session_id="t3:thread-a", summary="3", speech="different text"
    )
    assert svc2.store.find_one(id=r1["reply_id"]) is None
    assert svc2.store.find_one(id=r2["reply_id"]) is not None
    assert shared_path.is_file()

    # Evicting r2 finally removes the unreferenced blob
    await lru_voice.create_voice_reply(
        session_id="t3:thread-a", summary="4", speech="another distinct"
    )
    assert svc2.store.find_one(id=r2["reply_id"]) is None
    assert not shared_path.exists()

    # 3. Transient backend disconnect preserves VoiceReply history
    from assistant.actions.agents import clear_backend_entities

    clear_backend_entities(svc2.store, "t3")
    remaining_replies = [
        e for e in svc2.store.find(type=VoiceReply) if isinstance(e, VoiceReply)
    ]
    assert len(remaining_replies) == 2


@pytest.mark.asyncio
async def test_mcp_rpc_and_http_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _service, _backend, _blobs, voice_service = _make_stack(tmp_path)

    # 1. Direct MCP protocol flow: initialize -> tools/list -> vii_list_sessions -> vii_voice_reply
    init = await handle_mcp_rpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        },
        voice_service,
    )
    assert init is not None and init["result"]["serverInfo"]["name"] == "vii"

    listed = await handle_mcp_rpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, voice_service
    )
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {"vii_voice_reply", "vii_list_sessions", "vii_get_screenshot"}

    sessions_call = await handle_mcp_rpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "vii_list_sessions", "arguments": {}},
        },
        voice_service,
    )
    sessions_payload = json.loads(sessions_call["result"]["content"][0]["text"])
    assert len(sessions_payload["sessions"]) == 2

    reply_call = await handle_mcp_rpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "vii_voice_reply",
                "arguments": {
                    "session_id": "t3:thread-a",
                    "summary": "Ready to review.",
                    "speech": "Your changes are ready to review.",
                },
            },
        },
        voice_service,
    )
    reply_payload = json.loads(reply_call["result"]["content"][0]["text"])
    assert reply_payload["cached_audio"] is True
    assert reply_payload["session_id"] == "t3:thread-a"

    # 2. HTTP route enforces loopback Host + rejects browser Origin headers
    monkeypatch.setattr(vii, "_voice_replies", voice_service)
    app = create_desktop_app(mount_web_app=False)
    client = TestClient(app, base_url="http://127.0.0.1:51177")

    resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": 10, "method": "ping"})
    assert resp.status_code == 200
    assert resp.json()["result"] == {}

    notif = client.post(
        "/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"}
    )
    assert notif.status_code == 202

    cross_origin = client.post(
        "/mcp",
        headers={"Origin": "https://evil.example"},
        json={"jsonrpc": "2.0", "id": 11, "method": "ping"},
    )
    assert cross_origin.status_code == 403

    # 3. Protocol version negotiation + malformed JSON-RPC rejection
    bad_ver_init = await handle_mcp_rpc(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "initialize",
            "params": {"protocolVersion": "1999-01-01"},
        },
        voice_service,
    )
    assert (
        bad_ver_init is not None
        and bad_ver_init["result"]["protocolVersion"] != "1999-01-01"
    )

    missing_id_call = await handle_mcp_rpc(
        {
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "vii_list_sessions"},
        },
        voice_service,
    )
    assert missing_id_call is not None and missing_id_call["error"]["code"] == -32600

    bad_hdr = client.post(
        "/mcp",
        headers={"MCP-Protocol-Version": "1999-01-01"},
        json={"jsonrpc": "2.0", "id": 13, "method": "ping"},
    )
    assert bad_hdr.status_code == 400


@pytest.mark.asyncio
async def test_streaming_voice_reply_publishes_chunks_live_and_evicts_chunk_blobs(
    tmp_path: Path,
) -> None:
    observed_states: list[tuple[str, int]] = []

    class _StreamingSynth:
        async def synthesize(
            self, text: str, *, voice: str | None = None
        ) -> SynthesizedSpeech:
            del text, voice
            raise AssertionError("Should use synthesize_stream when available")

        async def synthesize_stream(self, text: str, *, voice: str | None = None):
            del text, voice
            for idx, (word, seed) in enumerate(
                [("Hello", b"\x01\x00"), ("world", b"\x02\x00")]
            ):
                pcm = seed * 2400  # 100ms at 24kHz
                yield SynthesizedChunk(
                    index=idx,
                    pcm16=pcm,
                    audio_bytes=pcm16_to_wav(pcm, sample_rate=24000),
                    mime="audio/wav",
                    sample_rate=24000,
                    duration_ms=100,
                    offset_ms=idx * 100,
                    words=[
                        WordTiming(
                            word=word,
                            start_ms=idx * 100,
                            end_ms=idx * 100 + 90,
                        )
                    ],
                )

    service, _backend, blobs, voice_service = _make_stack(
        tmp_path, synth=_StreamingSynth(), max_cached_replies=1  # type: ignore[arg-type]
    )
    voice_service.set_phone_focus("conn-1", "t3:thread-a", foreground=True)

    def _on_delta(delta, _origin=None):
        for ch in delta.changes():
            ent = service.store.find_one(id=ch.entity_id)
            if isinstance(ent, VoiceReply):
                chunks = json.loads(ent.chunks_json)
                observed_states.append((ent.status, len(chunks)))

    service.store.add_on_changes_callback(_on_delta)

    # 1. Streaming reply publishes incremental `streaming` deltas before finalizing as `ready`
    res = await voice_service.create_voice_reply(
        session_id="t3:thread-a",
        summary="Streaming check.",
        speech="Hello world.",
    )
    assert res["cached_audio"] is True
    assert res["duration_ms"] == 200
    assert observed_states == [("streaming", 1), ("streaming", 2), ("ready", 2)]

    reply = service.store.find_one(id=res["reply_id"])
    assert isinstance(reply, VoiceReply)
    chunk_paths = [c["audio_path"] for c in json.loads(reply.chunks_json)]
    combined_path = reply.audio_path
    assert len(chunk_paths) == 2
    assert combined_path not in chunk_paths
    for p in [*chunk_paths, combined_path]:
        assert blobs.get_path(p) is not None

    # 2. Evicting the reply removes both the combined WAV and per-chunk blobs
    res2 = await voice_service.create_voice_reply(
        session_id="t3:thread-b",
        summary="Second reply.",
        speech="Next message.",
    )
    assert res2["reply_id"] != res["reply_id"]
    assert service.store.find_one(id=res["reply_id"]) is None
    # Same chunk bytes are referenced by res2, so verify eviction removes blobs when unreferenced
    # by creating a non-overlapping single-shot reply with max_cached_replies=1
    voice_service._synthesizer = _FakeSynthesizer()
    await voice_service.create_voice_reply(
        session_id="t3:thread-a",
        summary="Third reply.",
        speech="Unique third reply text.",
    )
    for p in [*chunk_paths, combined_path]:
        assert blobs.get_path(p) is None

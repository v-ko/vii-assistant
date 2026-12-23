"""Voice reply synthesis, caching, routing, and interruption tracking."""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import uuid
import wave
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from sivkit.storage.blob_store import BlobStore

from assistant.actions.agents import (
    remove_voice_reply,
    update_voice_reply_playback,
    upsert_voice_reply,
)
from assistant.agents.service import AgentSessionService
from assistant.model.agent_control import AgentSession, VoiceReply
from assistant.services.fcm_push import FcmPushError, FcmPushService

log = logging.getLogger(__name__)

DEFAULT_MAX_CACHED_REPLIES = 40
MAX_SUMMARY_CHARS = 240
MAX_SPEECH_CHARS = 8000


@dataclass(frozen=True, slots=True)
class WordTiming:
    word: str
    start_ms: int
    end_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
        }


@dataclass(frozen=True, slots=True)
class SynthesizedSpeech:
    audio_bytes: bytes
    mime: str
    sample_rate: int
    duration_ms: int
    words: list[WordTiming]


@dataclass(frozen=True, slots=True)
class SynthesizedChunk:
    index: int
    pcm16: bytes
    audio_bytes: bytes
    mime: str
    sample_rate: int
    duration_ms: int
    offset_ms: int
    words: list[WordTiming]


class TtsSynthesizer(Protocol):
    async def synthesize(
        self, text: str, *, voice: str | None = None
    ) -> SynthesizedSpeech: ...


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    """Wrap mono 16-bit signed little-endian PCM bytes in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _parse_word_timings_payload(items: Any) -> list[WordTiming]:
    words: list[WordTiming] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        word = str(item.get("word") or "")
        if not word:
            continue
        words.append(
            WordTiming(
                word=word,
                start_ms=max(0, int(item.get("start_ms") or 0)),
                end_ms=max(0, int(item.get("end_ms") or 0)),
            )
        )
    return words


def _extract_reply_blob_paths(reply: VoiceReply) -> set[str]:
    paths: set[str] = set()
    if reply.audio_path:
        paths.add(reply.audio_path)
    if reply.chunks_json:
        try:
            chunks = json.loads(reply.chunks_json)
            if isinstance(chunks, list):
                for item in chunks:
                    if isinstance(item, dict):
                        p = item.get("audio_path")
                        if isinstance(p, str) and p:
                            paths.add(p)
        except Exception:  # noqa: BLE001
            pass
    return paths


class InferenceServerTtsSynthesizer:
    """Synthesizes speech via the remote inference server's `/tts` and `/tts/stream` endpoints."""

    def __init__(self, inference_client: Any, *, default_voice: str = "alba") -> None:
        self._client = inference_client
        self._default_voice = default_voice

    async def synthesize(
        self, text: str, *, voice: str | None = None
    ) -> SynthesizedSpeech:
        payload = await self._client.synthesize_speech(
            text, voice=voice or self._default_voice
        )
        sample_rate = int(payload.get("sample_rate") or 24000)
        pcm_b64 = str(payload.get("audio_pcm16_b64") or "")
        if not pcm_b64:
            raise RuntimeError("TTS server returned empty audio payload")
        pcm_bytes = base64.b64decode(pcm_b64)
        wav_bytes = pcm16_to_wav(pcm_bytes, sample_rate=sample_rate)
        duration_ms = int(payload.get("duration_ms") or 0)
        if duration_ms <= 0 and sample_rate > 0:
            duration_ms = int(round((len(pcm_bytes) / 2) / sample_rate * 1000))
        words = _parse_word_timings_payload(payload.get("words"))
        return SynthesizedSpeech(
            audio_bytes=wav_bytes,
            mime="audio/wav",
            sample_rate=sample_rate,
            duration_ms=duration_ms,
            words=words,
        )

    async def synthesize_stream(
        self, text: str, *, voice: str | None = None
    ) -> AsyncIterator[SynthesizedChunk]:
        stream_fn = getattr(self._client, "synthesize_speech_stream", None)
        if not callable(stream_fn):
            single = await self.synthesize(text, voice=voice)
            # Extract raw PCM16 body from WAV when falling back to non-streaming client.
            with wave.open(io.BytesIO(single.audio_bytes), "rb") as wf:
                pcm_bytes = wf.readframes(wf.getnframes())
            yield SynthesizedChunk(
                index=0,
                pcm16=pcm_bytes,
                audio_bytes=single.audio_bytes,
                mime=single.mime,
                sample_rate=single.sample_rate,
                duration_ms=single.duration_ms,
                offset_ms=0,
                words=single.words,
            )
            return

        async for payload in stream_fn(text, voice=voice or self._default_voice):
            sample_rate = int(payload.get("sample_rate") or 24000)
            pcm_b64 = str(payload.get("audio_pcm16_b64") or "")
            if not pcm_b64:
                continue
            pcm_bytes = base64.b64decode(pcm_b64)
            wav_bytes = pcm16_to_wav(pcm_bytes, sample_rate=sample_rate)
            duration_ms = int(payload.get("duration_ms") or 0)
            if duration_ms <= 0 and sample_rate > 0:
                duration_ms = int(round((len(pcm_bytes) / 2) / sample_rate * 1000))
            offset_ms = max(0, int(payload.get("offset_ms") or 0))
            index = max(0, int(payload.get("index") or 0))
            words = _parse_word_timings_payload(payload.get("words"))
            yield SynthesizedChunk(
                index=index,
                pcm16=pcm_bytes,
                audio_bytes=wav_bytes,
                mime="audio/wav",
                sample_rate=sample_rate,
                duration_ms=duration_ms,
                offset_ms=offset_ms,
                words=words,
            )


VOICE_TURN_PREFIX = "[Voice]"


def format_voice_call_header(session_id: str) -> str:
    return (
        f'[Vii voice call active | session_id="{session_id}". '
        "Reply verbally to this and any `[Voice]`-prefixed user messages using MCP tool "
        "`vii_voice_reply` (server `vii`) with JSON args "
        '`{"session_id": "<above>", "summary": "<1-sentence summary>", '
        '"speech": "<plain spoken text, no markdown/code>"}` '
        "(skip reading its schema file if already callable). "
        "Stay silent on plain non-`[Voice]` messages. "
        "Put visual details like code, tables, or diagrams in normal chat.]"
    )


def format_interrupted_note(heard_tail: str) -> str:
    cleaned = " ".join(heard_tail.split())
    return f'[Voice playback stopped after: "{cleaned}"]'


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rpc_error(req_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": req_id, "error": {"code": code, "message": message}}


class VoiceReplyService:
    """Owns spoken replies, audio blob caching, phone focus routing, and interrupt state."""

    def __init__(
        self,
        agent_sessions: AgentSessionService,
        blob_store: BlobStore,
        *,
        synthesizer: TtsSynthesizer | None = None,
        fcm_push: FcmPushService | None = None,
        max_cached_replies: int = DEFAULT_MAX_CACHED_REPLIES,
    ) -> None:
        self._agent_sessions = agent_sessions
        self._blob_store = blob_store
        self._synthesizer = synthesizer
        self._fcm_push = fcm_push
        self._max_cached_replies = max(1, int(max_cached_replies))
        # conn_id -> (active_session_id, foreground)
        self._phone_focus: dict[str, tuple[str | None, bool]] = {}
        # session_id -> last interrupted heard tail pending injection into next prompt
        self._pending_interrupts: dict[str, str] = {}
        # session_ids that already received the full voice-call instruction header
        self._voice_header_sent: set[str] = set()
        # FIFO of reply_ids for bounded blob cache eviction (seeded from persisted store)
        existing_replies = sorted(
            (
                e
                for e in self._agent_sessions.store.find(type=VoiceReply)
                if isinstance(e, VoiceReply)
            ),
            key=lambda r: r.created_at or "",
        )
        self._reply_order: deque[str] = deque(r.id for r in existing_replies)
        self._evict_old_replies()

    # --- Phone focus tracking --------------------------------------------

    def set_phone_focus(
        self, conn_id: str, session_id: str | None, *, foreground: bool = True
    ) -> None:
        normalized = (
            session_id.strip()
            if isinstance(session_id, str) and session_id.strip()
            else None
        )
        self._phone_focus[conn_id] = (normalized, bool(foreground))

    def on_connection_closed(self, conn_id: str) -> None:
        self._phone_focus.pop(conn_id, None)

    def is_session_live_on_phone(self, session_id: str) -> bool:
        return any(
            foreground and active_id == session_id
            for active_id, foreground in self._phone_focus.values()
        )

    # --- Interruption & prompt preparation -------------------------------

    def record_interruption(
        self,
        session_id: str,
        reply_id: str,
        *,
        position_ms: int = 0,
        heard_tail: str = "",
        heard_char_offset: int | None = None,
    ) -> None:
        del position_ms
        if reply_id:
            update_voice_reply_playback(
                self._agent_sessions.store,
                reply_id,
                played=True,
                heard_char_offset=heard_char_offset,
            )
        cleaned = " ".join(heard_tail.split())
        if cleaned:
            self._pending_interrupts[session_id] = cleaned

    def consume_interruption(self, session_id: str) -> str | None:
        return self._pending_interrupts.pop(session_id, None)

    def ack_interruption_consumed(
        self, session_id: str, expected_tail: str | None
    ) -> None:
        """Clear a pending interruption only if it still matches what was sent."""
        if not expected_tail:
            return
        if self._pending_interrupts.get(session_id) == expected_tail:
            self._pending_interrupts.pop(session_id, None)

    def ack_prompt_sent(
        self,
        session_id: str,
        expected_tail: str | None,
        *,
        voice: bool = False,
    ) -> None:
        """Commit prompt-delivery state after backend.send_prompt succeeds."""
        self.ack_interruption_consumed(session_id, expected_tail)
        if voice:
            self._voice_header_sent.add(session_id)

    def prepare_prompt(
        self,
        session_id: str,
        text: str,
        *,
        voice: bool = False,
        interrupted_tail: str | None = None,
        consume: bool = True,
    ) -> str:
        """Attach voice-call header and/or interruption note to an outgoing prompt."""
        outgoing, consumed_tail = self.prepare_prompt_with_ack(
            session_id, text, voice=voice, interrupted_tail=interrupted_tail
        )
        if consume:
            self.ack_prompt_sent(session_id, consumed_tail, voice=voice)
        return outgoing

    def prepare_prompt_with_ack(
        self,
        session_id: str,
        text: str,
        *,
        voice: bool = False,
        interrupted_tail: str | None = None,
    ) -> tuple[str, str | None]:
        """Build outgoing prompt without mutating session state until send succeeds."""
        pending_tail = self._pending_interrupts.get(session_id)
        explicit_tail = (
            " ".join(interrupted_tail.split())
            if isinstance(interrupted_tail, str) and interrupted_tail.strip()
            else None
        )
        tail = explicit_tail or pending_tail
        prefix_parts: list[str] = []
        if voice:
            if session_id not in self._voice_header_sent:
                prefix_parts.append(format_voice_call_header(session_id))
            else:
                prefix_parts.append(VOICE_TURN_PREFIX)
        if tail:
            prefix_parts.append(format_interrupted_note(tail))
        if not prefix_parts:
            return text, pending_tail
        if prefix_parts == [VOICE_TURN_PREFIX] and text:
            return f"{VOICE_TURN_PREFIX} {text}", pending_tail
        header = "\n".join(prefix_parts)
        return (f"{header}\n\n{text}" if text else header), pending_tail

    # --- Session resolution & listing ------------------------------------

    def resolve_session(self, session_id_or_external: str) -> AgentSession:
        raw = session_id_or_external.strip()
        if not raw:
            raise KeyError("session_id must not be empty")
        store = self._agent_sessions.store
        direct = store.find_one(id=raw)
        if isinstance(direct, AgentSession):
            return direct
        matches = [
            e
            for e in store.find(type=AgentSession)
            if isinstance(e, AgentSession) and e.external_id == raw
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            ids = ", ".join(m.id for m in matches)
            raise KeyError(f"Ambiguous external session id {raw!r}; use one of: {ids}")
        raise KeyError(f"Unknown session: {raw}")

    def list_sessions(self) -> list[dict[str, Any]]:
        sessions = [
            e
            for e in self._agent_sessions.store.find(type=AgentSession)
            if isinstance(e, AgentSession)
        ]
        sessions.sort(key=lambda s: s.modified_at or "", reverse=True)
        return [
            {
                "session_id": s.id,
                "title": s.title,
                "status": s.status,
                "working_directory": s.working_directory,
                "pinned": s.pinned,
                "settled": s.settled,
                "is_subagent": s.is_subagent,
            }
            for s in sessions
        ]

    # --- Voice reply creation & delivery ---------------------------------

    async def create_voice_reply(
        self,
        *,
        session_id: str,
        summary: str,
        speech: str,
        voice: str | None = None,
    ) -> dict[str, Any]:
        clean_summary = " ".join(summary.split())
        clean_speech = speech.strip()
        if not clean_summary:
            raise ValueError("summary must not be empty")
        if not clean_speech:
            raise ValueError("speech must not be empty")
        if len(clean_summary) > MAX_SUMMARY_CHARS:
            clean_summary = clean_summary[: MAX_SUMMARY_CHARS - 1].rstrip() + "…"
        if len(clean_speech) > MAX_SPEECH_CHARS:
            clean_speech = clean_speech[:MAX_SPEECH_CHARS].rstrip()

        session = self.resolve_session(session_id)
        reply_id = f"vreply:{uuid.uuid4().hex[:12]}"
        created_at = _utc_now_iso()

        audio_path = ""
        audio_mime = ""
        sample_rate = 24000
        duration_ms = 0
        word_timings_json = "[]"
        chunks_json = "[]"
        status = "audio_unavailable"
        audio_error: str | None = None
        streamed_upsert = False

        if self._synthesizer is not None:
            stream_fn = getattr(self._synthesizer, "synthesize_stream", None)
            if callable(stream_fn):
                pcm_parts: list[bytes] = []
                chunk_entries: list[dict[str, Any]] = []
                all_words: list[WordTiming] = []
                stream_started_at = time.monotonic()
                last_chunk_at = stream_started_at
                first_chunk_ms: int | None = None
                try:
                    async for chunk in stream_fn(clean_speech, voice=voice):
                        chunk_arrived_at = time.monotonic()
                        synth_gap_ms = round((chunk_arrived_at - last_chunk_at) * 1000)
                        if first_chunk_ms is None:
                            first_chunk_ms = round(
                                (chunk_arrived_at - stream_started_at) * 1000
                            )
                        blob_t0 = time.monotonic()
                        chunk_blob = self._blob_store.add(chunk.audio_bytes, "wav")
                        blob_ms = round((time.monotonic() - blob_t0) * 1000)
                        last_chunk_at = time.monotonic()
                        log.info(
                            "TTS stream %s chunk #%d: dur=%dms synth_gap=%dms blob=%dms bytes=%d",
                            reply_id,
                            chunk.index,
                            chunk.duration_ms,
                            synth_gap_ms,
                            blob_ms,
                            len(chunk.audio_bytes),
                        )
                        sample_rate = chunk.sample_rate
                        audio_mime = chunk.mime
                        pcm_parts.append(chunk.pcm16)
                        all_words.extend(chunk.words)
                        duration_ms = max(
                            duration_ms, chunk.offset_ms + chunk.duration_ms
                        )
                        chunk_entries.append(
                            {
                                "index": chunk.index,
                                "audio_path": chunk_blob,
                                "duration_ms": chunk.duration_ms,
                                "offset_ms": chunk.offset_ms,
                            }
                        )
                        word_timings_json = json.dumps(
                            [w.to_dict() for w in all_words], separators=(",", ":")
                        )
                        chunks_json = json.dumps(chunk_entries, separators=(",", ":"))
                        audio_path = chunk_entries[0]["audio_path"]
                        status = "streaming"
                        existing = self._agent_sessions.store.find_one(id=reply_id)
                        played = (
                            existing.played
                            if isinstance(existing, VoiceReply)
                            else False
                        )
                        heard_offset = (
                            existing.heard_char_offset
                            if isinstance(existing, VoiceReply)
                            else 0
                        )
                        upsert_voice_reply(
                            self._agent_sessions.store,
                            VoiceReply(
                                id=reply_id,
                                session_id=session.id,
                                summary=clean_summary,
                                speech=clean_speech,
                                audio_path=audio_path,
                                audio_mime=audio_mime,
                                sample_rate=sample_rate,
                                duration_ms=duration_ms,
                                word_timings_json=word_timings_json,
                                chunks_json=chunks_json,
                                status="streaming",
                                heard_char_offset=heard_offset,
                                played=played,
                                created_at=created_at,
                            ),
                        )
                        streamed_upsert = True
                except Exception as exc:  # noqa: BLE001
                    log.warning("TTS streaming failed for %s: %s", session.id, exc)
                    audio_error = str(exc)

                if chunk_entries:
                    if len(chunk_entries) == 1:
                        audio_path = chunk_entries[0]["audio_path"]
                    else:
                        combined_wav = pcm16_to_wav(
                            b"".join(pcm_parts), sample_rate=sample_rate
                        )
                        audio_path = self._blob_store.add(combined_wav, "wav")
                    status = "ready"
                    total_wall_ms = round((time.monotonic() - stream_started_at) * 1000)
                    log.info(
                        "TTS stream %s ready: chunks=%d first_chunk=%dms total_dur=%dms total_wall=%dms",
                        reply_id,
                        len(chunk_entries),
                        first_chunk_ms or 0,
                        duration_ms,
                        total_wall_ms,
                    )
                elif audio_error is None:
                    audio_error = "TTS server returned empty audio stream"
            else:
                try:
                    synth = await self._synthesizer.synthesize(
                        clean_speech, voice=voice
                    )
                    audio_path = self._blob_store.add(synth.audio_bytes, "wav")
                    audio_mime = synth.mime
                    sample_rate = synth.sample_rate
                    duration_ms = synth.duration_ms
                    word_timings_json = json.dumps(
                        [w.to_dict() for w in synth.words], separators=(",", ":")
                    )
                    status = "ready"
                except Exception as exc:  # noqa: BLE001
                    log.warning("TTS synthesis failed for %s: %s", session.id, exc)
                    audio_error = str(exc)
        else:
            audio_error = "TTS synthesizer not configured"

        existing_final = (
            self._agent_sessions.store.find_one(id=reply_id)
            if streamed_upsert
            else None
        )
        reply = VoiceReply(
            id=reply_id,
            session_id=session.id,
            summary=clean_summary,
            speech=clean_speech,
            audio_path=audio_path,
            audio_mime=audio_mime,
            sample_rate=sample_rate,
            duration_ms=duration_ms,
            word_timings_json=word_timings_json,
            chunks_json=chunks_json,
            status=status,
            heard_char_offset=(
                existing_final.heard_char_offset
                if isinstance(existing_final, VoiceReply)
                else 0
            ),
            played=(
                existing_final.played
                if isinstance(existing_final, VoiceReply)
                else False
            ),
            created_at=created_at,
        )
        upsert_voice_reply(self._agent_sessions.store, reply)
        self._reply_order.append(reply.id)
        self._evict_old_replies()

        delivered = "queued"
        if self.is_session_live_on_phone(session.id):
            delivered = "live"
        elif self._fcm_push is not None:
            try:
                await self._fcm_push.send_push(
                    push_type="alert",
                    title=session.title or "Vii",
                    body=clean_summary,
                    session_id=session.id,
                    reply_id=reply.id,
                )
                delivered = "notified"
            except FcmPushError as exc:
                log.info("Skipping FCM push for %s: %s", session.id, exc)
            except Exception as exc:  # noqa: BLE001
                log.warning("Unexpected FCM push failure for %s: %s", session.id, exc)

        result: dict[str, Any] = {
            "reply_id": reply.id,
            "session_id": session.id,
            "delivered": delivered,
            "cached_audio": status == "ready",
            "duration_ms": duration_ms,
        }
        if audio_error:
            result["audio_error"] = audio_error
        return result

    def _is_blob_still_referenced(self, audio_path: str) -> bool:
        for entity in self._agent_sessions.store.find(type=VoiceReply):
            if isinstance(
                entity, VoiceReply
            ) and audio_path in _extract_reply_blob_paths(entity):
                return True
        return False

    def _evict_old_replies(self) -> None:
        while len(self._reply_order) > self._max_cached_replies:
            oldest_id = self._reply_order.popleft()
            removed = remove_voice_reply(self._agent_sessions.store, oldest_id)
            if removed is None:
                continue
            for blob_path in _extract_reply_blob_paths(removed):
                if not self._is_blob_still_referenced(blob_path):
                    try:
                        self._blob_store.remove(blob_path)
                    except Exception:  # noqa: BLE001
                        log.debug("Failed to delete evicted voice blob %s", blob_path)

    # --- Phone RPC dispatcher --------------------------------------------

    async def handle_rpc(self, payload: Any, *, conn_id: str) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return _rpc_error(
                None, "invalid_request", "RPC message must be a JSON object"
            )
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, "invalid_params", "params must be a JSON object")

        try:
            if method == "phone.set_active_session":
                raw_sid = params.get("session_id")
                if raw_sid is not None and not isinstance(raw_sid, str):
                    raise ValueError("session_id must be a string or null")
                foreground = params.get("foreground", True)
                if not isinstance(foreground, bool):
                    raise ValueError("foreground must be a boolean")
                self.set_phone_focus(conn_id, raw_sid, foreground=foreground)
                return {"id": req_id, "result": {"ok": True}}

            if method == "voice.mark_played":
                reply_id = params.get("reply_id")
                if not isinstance(reply_id, str) or not reply_id.strip():
                    raise ValueError("reply_id must be a non-empty string")
                raw_offset = params.get("heard_char_offset")
                if raw_offset is not None and not isinstance(raw_offset, int):
                    raise ValueError("heard_char_offset must be an integer")
                update_voice_reply_playback(
                    self._agent_sessions.store,
                    reply_id.strip(),
                    played=True,
                    heard_char_offset=raw_offset,
                )
                return {"id": req_id, "result": {"ok": True}}

            if method == "voice.report_interrupted":
                session_id = params.get("session_id")
                if not isinstance(session_id, str) or not session_id.strip():
                    raise ValueError("session_id must be a non-empty string")
                reply_id = params.get("reply_id", "")
                if not isinstance(reply_id, str):
                    raise ValueError("reply_id must be a string")
                position_ms = params.get("position_ms", 0)
                if not isinstance(position_ms, (int, float)):
                    raise ValueError("position_ms must be a number")
                heard_tail = params.get("heard_tail", "")
                if not isinstance(heard_tail, str):
                    raise ValueError("heard_tail must be a string")
                raw_offset = params.get("heard_char_offset")
                if raw_offset is not None and not isinstance(raw_offset, int):
                    raise ValueError("heard_char_offset must be an integer")
                self.record_interruption(
                    session_id.strip(),
                    reply_id.strip(),
                    position_ms=int(position_ms),
                    heard_tail=heard_tail,
                    heard_char_offset=raw_offset,
                )
                return {"id": req_id, "result": {"ok": True}}

            return _rpc_error(req_id, "method_not_found", f"Unknown method: {method}")
        except ValueError as exc:
            return _rpc_error(req_id, "invalid_params", str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("Voice RPC %s failed", method)
            return _rpc_error(req_id, "internal", str(exc))

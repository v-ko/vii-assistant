"""Desktop dictation service turning phone WebRTC PCM audio into Parakeet transcripts.

Decoupled from AgentSessionService: receives 16 kHz mono Int16 PCM from `/ws/call-audio`,
controls dictation lifecycles via `dictation.*` JSON-RPC methods on `/ws/agent-rpc`, pushes
incremental stitched text on long utterances, and coordinates with desktop microphone
dictation via a shared `TranscriptionLock`.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from assistant.inference_client import InferenceServerClient
from assistant.services.pcm_chunker import PcmChunker
from assistant.services.transcription_lock import TranscriptionLock, transcription_lock
from assistant.services.transcription_orchestrator import TranscriptionOrchestrator
from assistant.services.wav_recorder import WavRecorder

log = logging.getLogger(__name__)

SendEvent = Callable[[str, dict[str, Any]], Awaitable[None]]

# Wait briefly after `dictation.finish` arrives on the data channel so the final in-flight
# WebRTC Opus + 40 ms AudioWorklet frames reach PcmChunker before flushing to Parakeet.
DEFAULT_TAIL_DRAIN_S = 0.25
DEFAULT_AUDIO_WAIT_S = 1.0
MAX_QUEUED_CHUNKS = 16


@dataclass
class _ActiveDictation:
    dictation_id: str
    conn_id: str
    stream_id: int
    chunker: PcmChunker
    chunks: asyncio.Queue[tuple[np.ndarray, float] | None]
    orchestrator: TranscriptionOrchestrator
    task: asyncio.Task[tuple[str, Exception | None]]
    send_event: SendEvent
    accepting_audio: bool = True
    finishing: bool = False
    bytes_received: int = 0
    error_code: str | None = None
    error_message: str | None = None
    recorder: WavRecorder | None = None
    event_tasks: set[asyncio.Task[Any]] = field(default_factory=set)


class PhoneDictationService:
    """Owns phone audio-channel STT sessions and their shared TranscriptionLock."""

    def __init__(
        self,
        inference_client: InferenceServerClient,
        *,
        lock: TranscriptionLock = transcription_lock,
        tail_drain_s: float = DEFAULT_TAIL_DRAIN_S,
        audio_wait_s: float = DEFAULT_AUDIO_WAIT_S,
        chunk_duration_s: float | None = None,
        overlap_duration_s: float | None = None,
        max_queued_chunks: int = MAX_QUEUED_CHUNKS,
        recordings_dir: Path | None = None,
        recording_prefix: str = "phone_recording_",
        max_saved_recordings: int = 5,
    ) -> None:
        self._inference_client = inference_client
        self._lock = lock
        self._tail_drain_s = tail_drain_s
        self._audio_wait_s = audio_wait_s
        self._chunk_duration_s = chunk_duration_s
        self._overlap_duration_s = overlap_duration_s
        self._max_queued_chunks = max_queued_chunks
        self._recordings_dir = recordings_dir
        self._recording_prefix = recording_prefix
        self._max_saved_recordings = max_saved_recordings
        self._active_stream_id: int | None = None
        self._next_stream_id = 0
        self._audio_ready = asyncio.Event()
        self._active: _ActiveDictation | None = None
        # Optional desktop UI hooks (recording overlay spectrum bars & status pill).
        self.on_listening_changed: Callable[[bool], None] | None = None
        self.on_transcribing_changed: Callable[[bool], None] | None = None
        self.on_audio: Callable[[bytes], None] | None = None

    @property
    def audio_connected(self) -> bool:
        return self._active_stream_id is not None

    @property
    def is_listening(self) -> bool:
        return self._active is not None and self._active.accepting_audio

    def attach_audio_stream(self) -> int:
        self._next_stream_id += 1
        stream_id = self._next_stream_id
        prev_stream = self._active_stream_id
        self._active_stream_id = stream_id
        self._audio_ready.set()
        # Any dictation bound to a superseded audio stream can no longer trust incoming audio.
        active = self._active
        if (
            active is not None
            and prev_stream is not None
            and active.stream_id == prev_stream
        ):
            self._fail_active(
                active, "audio_disconnected", "Phone audio stream was replaced"
            )
        log.info("Phone call-audio stream #%d attached", stream_id)
        return stream_id

    def detach_audio_stream(self, stream_id: int) -> None:
        if self._active_stream_id == stream_id:
            self._active_stream_id = None
            self._audio_ready.clear()
        active = self._active
        if (
            active is not None
            and active.stream_id == stream_id
            and active.accepting_audio
        ):
            self._fail_active(
                active, "audio_disconnected", "Phone audio stream disconnected"
            )
        log.info("Phone call-audio stream #%d detached", stream_id)

    def feed_audio(self, stream_id: int, pcm: bytes) -> None:
        active = self._active
        if (
            active is None
            or not active.accepting_audio
            or stream_id != self._active_stream_id
            or stream_id != active.stream_id
        ):
            return
        if not pcm:
            return
        active.bytes_received += len(pcm)
        if active.recorder is not None:
            active.recorder.write(pcm)
        if self.on_audio is not None:
            self.on_audio(pcm)
        for chunk in active.chunker.feed(pcm):
            try:
                active.chunks.put_nowait(chunk)
            except asyncio.QueueFull:
                self._fail_active(
                    active,
                    "backpressure",
                    "Transcription fell behind incoming audio; please retry",
                )
                return

    def on_connection_closed(self, conn_id: str) -> None:
        active = self._active
        if active is not None and active.conn_id == conn_id:
            log.info(
                "RPC connection %s closed; cancelling active dictation %s",
                conn_id,
                active.dictation_id,
            )
            self._cancel_active(active)

    def stop(self) -> None:
        if self._active is not None:
            self._cancel_active(self._active)

    async def handle_rpc(
        self,
        payload: Any,
        *,
        conn_id: str,
        send_event: SendEvent,
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return _rpc_error(
                None, "invalid_request", "RPC message must be a JSON object"
            )
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params")
        if not isinstance(method, str) or not method:
            return _rpc_error(req_id, "invalid_request", "Missing or invalid method")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, "invalid_params", "params must be a JSON object")

        try:
            if method == "dictation.start":
                result = await self._start_dictation(
                    conn_id=conn_id, send_event=send_event
                )
            elif method == "dictation.finish":
                dictation_id = _require_str(params, "dictation_id")
                result = await self._finish_dictation(
                    conn_id=conn_id, dictation_id=dictation_id
                )
            elif method == "dictation.cancel":
                raw_id = params.get("dictation_id")
                if raw_id is not None and not isinstance(raw_id, str):
                    raise ValueError("dictation_id must be a string")
                result = self._cancel_dictation(conn_id=conn_id, dictation_id=raw_id)
            else:
                return _rpc_error(
                    req_id, "invalid_params", f"Unknown RPC method: {method}"
                )
            return {"id": req_id, "result": result}
        except _DictationRpcError as exc:
            return _rpc_error(req_id, exc.code, exc.message)
        except ValueError as exc:
            return _rpc_error(req_id, "invalid_params", str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("Dictation RPC %s failed", method)
            return _rpc_error(req_id, "internal", str(exc))

    async def _start_dictation(
        self, *, conn_id: str, send_event: SendEvent
    ) -> dict[str, Any]:
        # Replacing an abandoned dictation from the same RPC connection is safe.
        if self._active is not None and self._active.conn_id == conn_id:
            self._cancel_active(self._active)

        if not self._lock.acquire("phone"):
            raise _DictationRpcError(
                "busy", "Desktop microphone is currently transcribing"
            )

        registered = False
        try:
            # Wait briefly in case WebRTC just reconnected and /ws/call-audio is opening.
            if not self._audio_ready.is_set():
                try:
                    await asyncio.wait_for(
                        self._audio_ready.wait(), timeout=self._audio_wait_s
                    )
                except asyncio.TimeoutError:
                    raise _DictationRpcError(
                        "audio_unavailable",
                        "Phone audio channel is not connected to desktop",
                    ) from None

            stream_id = self._active_stream_id
            if stream_id is None:
                raise _DictationRpcError(
                    "audio_unavailable",
                    "Phone audio channel is not connected to desktop",
                )

            chunker_kwargs: dict[str, float] = {}
            if self._chunk_duration_s is not None:
                chunker_kwargs["chunk_duration_s"] = self._chunk_duration_s
            if self._overlap_duration_s is not None:
                chunker_kwargs["overlap_duration_s"] = self._overlap_duration_s

            dictation_id = uuid.uuid4().hex[:12]
            chunker = PcmChunker(**chunker_kwargs)
            chunks: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue(
                maxsize=self._max_queued_chunks
            )
            orchestrator = TranscriptionOrchestrator(self._inference_client)
            if self.on_transcribing_changed is not None:
                orchestrator.set_on_transcribing_changed(self.on_transcribing_changed)

            active: _ActiveDictation | None = None

            async def _run() -> tuple[str, Exception | None]:
                try:
                    async for _delta in orchestrator.run(chunks):
                        if (
                            orchestrator.last_result
                            and active is not None
                            and self._active is active
                        ):
                            self._emit(
                                active,
                                "dictation.text",
                                {
                                    "dictation_id": dictation_id,
                                    "text": orchestrator.last_result.text.strip(),
                                },
                            )
                    text = (
                        orchestrator.last_result.text.strip()
                        if orchestrator.last_result
                        else ""
                    )
                    return text, None
                except asyncio.CancelledError:
                    return "", asyncio.CancelledError()
                except Exception as exc:  # noqa: BLE001
                    log.error("Phone dictation %s failed: %s", dictation_id, exc)
                    if active is not None and self._active is active:
                        active.accepting_audio = False
                        if active.recorder is not None:
                            active.recorder.close(remove_if_empty=True)
                        active.error_code = "transcription_failed"
                        active.error_message = str(exc)
                        self._lock.release("phone")
                        self._emit(
                            active,
                            "dictation.error",
                            {"dictation_id": dictation_id, "message": str(exc)},
                        )
                    return "", exc

            recorder: WavRecorder | None = None
            if self._recordings_dir is not None:
                recorder = WavRecorder(
                    self._recordings_dir,
                    prefix=self._recording_prefix,
                    max_saved=self._max_saved_recordings,
                )
                recorder.open()

            task = asyncio.ensure_future(_run())
            active = _ActiveDictation(
                dictation_id=dictation_id,
                conn_id=conn_id,
                stream_id=stream_id,
                chunker=chunker,
                chunks=chunks,
                orchestrator=orchestrator,
                task=task,
                send_event=send_event,
                recorder=recorder,
            )
            self._active = active
            registered = True
            self._notify_listening(True)
            log.info(
                "Started phone dictation %s (conn=%s, stream=%d)",
                dictation_id,
                conn_id,
                stream_id,
            )
            return {"dictation_id": dictation_id}
        finally:
            # Always release the lock if start fails or is cancelled before registration.
            if not registered:
                self._lock.release("phone")

    async def _finish_dictation(
        self, *, conn_id: str, dictation_id: str
    ) -> dict[str, Any]:
        active = self._active
        if (
            active is None
            or active.dictation_id != dictation_id
            or active.conn_id != conn_id
        ):
            raise _DictationRpcError("not_found", f"No active dictation {dictation_id}")
        if active.finishing:
            raise _DictationRpcError(
                "conflict", f"Dictation {dictation_id} is already finishing"
            )

        active.finishing = True
        completed_normally = False
        try:
            if active.error_code is not None:
                raise _DictationRpcError(
                    active.error_code, active.error_message or "Dictation failed"
                )

            if self._tail_drain_s > 0:
                await asyncio.sleep(self._tail_drain_s)

            # Re-verify after awaiting: cancel, disconnect, or stream loss may have fired.
            if self._active is not active:
                raise _DictationRpcError("cancelled", "Dictation was cancelled")
            if active.error_code is not None:
                raise _DictationRpcError(
                    active.error_code, active.error_message or "Dictation failed"
                )

            active.accepting_audio = False
            if active.recorder is not None:
                active.recorder.close(remove_if_empty=True)
            if active.bytes_received == 0:
                self._notify_listening(False)
                raise _DictationRpcError(
                    "no_audio", "No audio received from phone audio channel"
                )
            # Transition directly from bars -> transcribing pill without a 1-frame hide flicker.
            self._notify_transcribing(True)
            self._notify_listening(False)

            final_chunk = active.chunker.flush()
            if final_chunk is not None:
                await active.chunks.put(final_chunk)
            await active.chunks.put(None)

            text, err = await active.task
            if self._active is not active:
                raise _DictationRpcError("cancelled", "Dictation was cancelled")
            if isinstance(err, asyncio.CancelledError):
                raise _DictationRpcError("cancelled", "Dictation was cancelled")
            if err is not None:
                raise _DictationRpcError("transcription_failed", str(err))
            # Drop any still-queued partial push notifications before returning final text.
            for t in list(active.event_tasks):
                if not t.done():
                    t.cancel()
            active.event_tasks.clear()
            completed_normally = True
            return {"dictation_id": dictation_id, "text": text}
        finally:
            if self._active is active:
                if completed_normally:
                    self._active = None
                    self._lock.release("phone")
                else:
                    # Ensure worker task, orchestrator, and lock are torn down on any abnormal exit.
                    self._cancel_active(active)

    def _cancel_dictation(
        self, *, conn_id: str, dictation_id: str | None
    ) -> dict[str, Any]:
        active = self._active
        if active is None or active.conn_id != conn_id:
            return {"ok": True}
        if dictation_id is not None and active.dictation_id != dictation_id:
            return {"ok": True}
        self._cancel_active(active)
        return {"ok": True}

    def _fail_active(self, active: _ActiveDictation, code: str, message: str) -> None:
        if active.error_code is not None:
            return
        active.error_code = code
        active.error_message = message
        active.accepting_audio = False
        if active.recorder is not None:
            active.recorder.close(remove_if_empty=True)
        active.orchestrator.cancel()
        if not active.task.done():
            active.task.cancel()
        self._lock.release("phone")
        self._notify_listening(False)
        self._notify_transcribing(False)
        if self._active is active:
            self._emit(
                active,
                "dictation.error",
                {"dictation_id": active.dictation_id, "message": message},
            )

    def _cancel_active(self, active: _ActiveDictation) -> None:
        active.accepting_audio = False
        if active.recorder is not None:
            active.recorder.close(remove_if_empty=True)
        active.orchestrator.cancel()
        if not active.task.done():
            active.task.cancel()
        for t in list(active.event_tasks):
            if not t.done():
                t.cancel()
        active.event_tasks.clear()
        if self._active is active:
            self._active = None
            self._lock.release("phone")
            self._notify_listening(False)
            self._notify_transcribing(False)

    def _notify_listening(self, active: bool) -> None:
        if self.on_listening_changed is not None:
            self.on_listening_changed(active)

    def _notify_transcribing(self, active: bool) -> None:
        if self.on_transcribing_changed is not None:
            self.on_transcribing_changed(active)

    def _emit(
        self, active: _ActiveDictation, event: str, params: dict[str, Any]
    ) -> None:
        task = asyncio.ensure_future(active.send_event(event, params))
        active.event_tasks.add(task)
        task.add_done_callback(active.event_tasks.discard)


class _DictationRpcError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _require_str(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing or invalid {key}")
    return value


def _rpc_error(req_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": req_id, "error": {"code": code, "message": message}}

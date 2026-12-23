"""Desktop dictation service turning phone WebRTC PCM audio into Parakeet transcripts.

Decoupled from AgentSessionService: receives 16 kHz mono Int16 PCM from `/ws/call-audio`,
controls dictation lifecycles via `dictation.*` JSON-RPC methods on `/ws/agent-rpc`, pushes
incremental stitched text on long utterances, and coordinates with desktop microphone
dictation via a shared `TranscriptionLock`.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sivkit.storage.blob_store import BlobStore, UnsafePath

from assistant.inference_client import InferenceServerClient
from assistant.services.audio_decode import decode_audio_to_pcm16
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
DEFAULT_RECOVERY_TTL_S = 300.0
DEFAULT_MAX_RECOVERED = 10
DEFAULT_BLOB_CACHE_TTL_S = 900.0
DEFAULT_MAX_BLOB_CACHE = 64
PCM_BYTES_PER_SECOND = 16000 * 2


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
    flushed: bool = False
    explicitly_cancelled: bool = False
    bytes_received: int = 0
    error_code: str | None = None
    error_message: str | None = None
    recorder: WavRecorder | None = None
    event_tasks: set[asyncio.Task[Any]] = field(default_factory=set)


@dataclass
class _RecoveringDictation:
    dictation_id: str
    task: asyncio.Task[tuple[str, Exception | None]]
    orchestrator: TranscriptionOrchestrator
    duration_ms: int
    feeder_task: asyncio.Task[None] | None = None


@dataclass
class _RecoveredDictation:
    dictation_id: str
    text: str
    duration_ms: int
    finished_at: float
    error: str | None = None


@dataclass
class _CachedBlobTranscript:
    text: str
    duration_ms: int
    cached_at: float


class PhoneDictationService:
    """Owns phone audio-channel STT sessions and their shared TranscriptionLock."""

    def __init__(
        self,
        inference_client: InferenceServerClient,
        *,
        lock: TranscriptionLock = transcription_lock,
        blob_store: BlobStore | None = None,
        tail_drain_s: float = DEFAULT_TAIL_DRAIN_S,
        audio_wait_s: float = DEFAULT_AUDIO_WAIT_S,
        chunk_duration_s: float | None = None,
        overlap_duration_s: float | None = None,
        max_queued_chunks: int = MAX_QUEUED_CHUNKS,
        recordings_dir: Path | None = None,
        recording_prefix: str = "phone_recording_",
        max_saved_recordings: int = 5,
        recovery_ttl_s: float = DEFAULT_RECOVERY_TTL_S,
        max_recovered: int = DEFAULT_MAX_RECOVERED,
        blob_cache_ttl_s: float = DEFAULT_BLOB_CACHE_TTL_S,
        max_blob_cache: int = DEFAULT_MAX_BLOB_CACHE,
    ) -> None:
        self._inference_client = inference_client
        self._lock = lock
        self._blob_store = blob_store
        self._tail_drain_s = tail_drain_s
        self._audio_wait_s = audio_wait_s
        self._chunk_duration_s = chunk_duration_s
        self._overlap_duration_s = overlap_duration_s
        self._max_queued_chunks = max_queued_chunks
        self._recordings_dir = recordings_dir
        self._recording_prefix = recording_prefix
        self._max_saved_recordings = max_saved_recordings
        self._recovery_ttl_s = recovery_ttl_s
        self._max_recovered = max(1, max_recovered)
        self._blob_cache_ttl_s = blob_cache_ttl_s
        self._max_blob_cache = max(1, max_blob_cache)
        self._active_stream_id: int | None = None
        self._next_stream_id = 0
        self._audio_ready = asyncio.Event()
        self._active: _ActiveDictation | None = None
        self._recovering: dict[str, _RecoveringDictation] = {}
        self._recovered: OrderedDict[str, _RecoveredDictation] = OrderedDict()
        self._blob_cache: OrderedDict[str, _CachedBlobTranscript] = OrderedDict()
        self._inflight_blobs: dict[str, asyncio.Future[dict[str, Any]]] = {}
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

    @property
    def max_saved_recordings(self) -> int:
        return self._max_saved_recordings

    @max_saved_recordings.setter
    def max_saved_recordings(self, value: int) -> None:
        self._max_saved_recordings = max(0, int(value))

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
            if active.bytes_received > 0:
                log.info(
                    "Phone call-audio stream #%d detached with %d bytes; finalizing dictation %s for recovery",
                    stream_id,
                    active.bytes_received,
                    active.dictation_id,
                )
                self._emit(
                    active,
                    "dictation.error",
                    {
                        "dictation_id": active.dictation_id,
                        "code": "audio_disconnected",
                        "message": "Phone audio stream disconnected",
                    },
                )
                self._finalize_for_recovery(active, preserve_events=True)
            else:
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
            if active.bytes_received > 0 and not active.explicitly_cancelled:
                log.info(
                    "RPC connection %s closed with %d bytes; finalizing dictation %s for recovery",
                    conn_id,
                    active.bytes_received,
                    active.dictation_id,
                )
                self._finalize_for_recovery(active)
            else:
                log.info(
                    "RPC connection %s closed; cancelling active dictation %s",
                    conn_id,
                    active.dictation_id,
                )
                self._cancel_active(active)

    def stop(self) -> None:
        if self._active is not None:
            self._cancel_active(self._active)
        for rec in list(self._recovering.values()):
            rec.orchestrator.cancel()
            if rec.feeder_task is not None and not rec.feeder_task.done():
                rec.feeder_task.cancel()
            if not rec.task.done():
                rec.task.cancel()
        self._recovering.clear()
        self._recovered.clear()
        self._blob_cache.clear()
        self._inflight_blobs.clear()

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
            elif method == "dictation.transcribe_blob":
                blob_path = _require_str(params, "blob_path")
                client_id = _optional_str(params, "dictation_client_id")
                raw_delete = params.get("delete_blob", True)
                if not isinstance(raw_delete, bool):
                    raise ValueError("delete_blob must be a boolean")
                result = await self._transcribe_blob(
                    blob_path=blob_path,
                    dictation_client_id=client_id,
                    delete_blob=raw_delete,
                )
            elif method == "dictation.recover":
                dictation_id = _require_str(params, "dictation_id")
                result = await self._recover_dictation(dictation_id=dictation_id)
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

            active.flushed = True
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
        except asyncio.CancelledError:
            # RPC transport disconnected while finish was waiting on tail drain or Parakeet:
            # keep finishing in the background so `dictation.recover` can retrieve the text.
            if (
                self._active is active
                and active.bytes_received > 0
                and not active.explicitly_cancelled
            ):
                log.info(
                    "dictation.finish for %s interrupted by transport cancel (%d bytes); finalizing for recovery",
                    dictation_id,
                    active.bytes_received,
                )
                self._finalize_for_recovery(active)
            raise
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
        active.explicitly_cancelled = True
        self._cancel_active(active)
        return {"ok": True}

    async def _transcribe_blob(
        self,
        *,
        blob_path: str,
        dictation_client_id: str | None = None,
        delete_blob: bool = True,
    ) -> dict[str, Any]:
        self._prune_blob_cache()
        if dictation_client_id is not None:
            cached = self._blob_cache.get(dictation_client_id)
            if cached is not None:
                self._blob_cache.move_to_end(dictation_client_id)
                return {
                    "text": cached.text,
                    "dictation_client_id": dictation_client_id,
                    "duration_ms": cached.duration_ms,
                }
            inflight = self._inflight_blobs.get(dictation_client_id)
            if inflight is not None:
                return dict(await asyncio.shield(inflight))

        if self._blob_store is None:
            raise _DictationRpcError(
                "unavailable", "Blob store is not configured on desktop"
            )
        try:
            abs_path = self._blob_store.get_path(blob_path)
        except UnsafePath:
            raise _DictationRpcError("invalid_params", "Invalid blob path") from None
        if abs_path is None:
            raise _DictationRpcError("not_found", f"Blob not found: {blob_path}")

        if not self._lock.acquire("phone"):
            raise _DictationRpcError(
                "busy", "Desktop microphone or dictation is currently transcribing"
            )

        loop = asyncio.get_running_loop()
        inflight_fut: asyncio.Future[dict[str, Any]] | None = None
        if dictation_client_id is not None:
            inflight_fut = loop.create_future()
            self._inflight_blobs[dictation_client_id] = inflight_fut

        self._notify_transcribing(True)
        try:
            try:
                pcm = await asyncio.to_thread(decode_audio_to_pcm16, abs_path)
            except ValueError as exc:
                raise _DictationRpcError("invalid_audio", str(exc)) from None
            except FileNotFoundError:
                raise _DictationRpcError(
                    "not_found", f"Blob not found: {blob_path}"
                ) from None

            if not pcm:
                raise _DictationRpcError(
                    "no_audio", "Uploaded audio clip contains no audio"
                )

            if self._recordings_dir is not None:
                recorder = WavRecorder(
                    self._recordings_dir,
                    prefix=self._recording_prefix,
                    max_saved=self._max_saved_recordings,
                )
                recorder.open()
                recorder.write(pcm)
                recorder.close(remove_if_empty=True)

            chunker_kwargs: dict[str, float] = {}
            if self._chunk_duration_s is not None:
                chunker_kwargs["chunk_duration_s"] = self._chunk_duration_s
            if self._overlap_duration_s is not None:
                chunker_kwargs["overlap_duration_s"] = self._overlap_duration_s
            chunker = PcmChunker(**chunker_kwargs)

            emitted = chunker.feed(pcm)
            final_chunk = chunker.flush()
            if final_chunk is not None:
                emitted.append(final_chunk)

            chunks: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue()
            for item in emitted:
                chunks.put_nowait(item)
            chunks.put_nowait(None)

            orchestrator = TranscriptionOrchestrator(self._inference_client)
            try:
                async for _delta in orchestrator.run(chunks):
                    pass
            except Exception as exc:  # noqa: BLE001
                raise _DictationRpcError("transcription_failed", str(exc)) from None

            text = (
                orchestrator.last_result.text.strip()
                if orchestrator.last_result
                else ""
            )
            duration_ms = round(len(pcm) / PCM_BYTES_PER_SECOND * 1000)
            result: dict[str, Any] = {
                "text": text,
                "duration_ms": duration_ms,
            }
            if dictation_client_id is not None:
                result["dictation_client_id"] = dictation_client_id
                self._cache_blob_transcript(dictation_client_id, text, duration_ms)

            if delete_blob:
                try:
                    await asyncio.to_thread(self._blob_store.remove, blob_path)
                except Exception as exc:  # noqa: BLE001
                    log.debug("Could not delete dictation blob %s: %s", blob_path, exc)

            if inflight_fut is not None and not inflight_fut.done():
                inflight_fut.set_result(dict(result))
            return result
        except Exception as exc:  # noqa: BLE001
            if inflight_fut is not None and not inflight_fut.done():
                inflight_fut.set_exception(exc)
                # Mark exception retrieved in case no secondary waiter attaches.
                inflight_fut.exception()
            raise
        finally:
            if dictation_client_id is not None:
                self._inflight_blobs.pop(dictation_client_id, None)
            self._lock.release("phone")
            self._notify_transcribing(False)

    async def _recover_dictation(self, *, dictation_id: str) -> dict[str, Any]:
        self._prune_recovered()
        cached = self._recovered.get(dictation_id)
        if cached is not None:
            self._recovered.move_to_end(dictation_id)
            if cached.error is not None:
                raise _DictationRpcError("transcription_failed", cached.error)
            return {
                "dictation_id": dictation_id,
                "found": True,
                "text": cached.text,
                "duration_ms": cached.duration_ms,
            }

        recovering = self._recovering.get(dictation_id)
        if recovering is not None:
            text, err = await asyncio.shield(recovering.task)
            if isinstance(err, asyncio.CancelledError):
                return {
                    "dictation_id": dictation_id,
                    "found": False,
                    "text": "",
                    "duration_ms": 0,
                }
            if err is not None:
                raise _DictationRpcError("transcription_failed", str(err))
            return {
                "dictation_id": dictation_id,
                "found": True,
                "text": text,
                "duration_ms": recovering.duration_ms,
            }

        return {
            "dictation_id": dictation_id,
            "found": False,
            "text": "",
            "duration_ms": 0,
        }

    def _finalize_for_recovery(
        self, active: _ActiveDictation, *, preserve_events: bool = False
    ) -> None:
        """Detach an interrupted dictation and finish transcribing received audio in the background."""
        dictation_id = active.dictation_id
        active.accepting_audio = False
        if active.recorder is not None:
            active.recorder.close(remove_if_empty=True)
        # Prevent background completion from clobbering UI state of any newer live dictation.
        active.orchestrator.set_on_transcribing_changed(None)
        if not preserve_events:
            for t in list(active.event_tasks):
                if not t.done():
                    t.cancel()
            active.event_tasks.clear()
        if self._active is active:
            self._active = None
            self._lock.release("phone")
            self._notify_listening(False)
            self._notify_transcribing(False)

        duration_ms = round(active.bytes_received / PCM_BYTES_PER_SECOND * 1000)

        feeder_task: asyncio.Task[None] | None = None
        if not active.flushed:
            active.flushed = True
            final_chunk = active.chunker.flush()
            pushed_final = final_chunk is None
            try:
                if final_chunk is not None:
                    active.chunks.put_nowait(final_chunk)
                    pushed_final = True
                active.chunks.put_nowait(None)
            except asyncio.QueueFull:

                async def _feed_tail() -> None:
                    if not pushed_final and final_chunk is not None:
                        await active.chunks.put(final_chunk)
                    await active.chunks.put(None)

                feeder_task = asyncio.ensure_future(_feed_tail())

        rec = _RecoveringDictation(
            dictation_id=dictation_id,
            task=active.task,
            orchestrator=active.orchestrator,
            duration_ms=duration_ms,
            feeder_task=feeder_task,
        )
        self._recovering[dictation_id] = rec

        def _on_recovery_done(task: asyncio.Task[tuple[str, Exception | None]]) -> None:
            if self._recovering.get(dictation_id) is rec:
                self._recovering.pop(dictation_id, None)
            if task.cancelled():
                return
            try:
                text, err = task.result()
            except Exception as exc:  # noqa: BLE001
                text, err = "", exc
            if isinstance(err, asyncio.CancelledError):
                return
            self._store_recovered(
                _RecoveredDictation(
                    dictation_id=dictation_id,
                    text=text,
                    duration_ms=duration_ms,
                    finished_at=time.monotonic(),
                    error=str(err) if err is not None else None,
                )
            )
            log.info(
                "Cached recovered dictation %s (%d ms, %d chars)",
                dictation_id,
                duration_ms,
                len(text),
            )

        active.task.add_done_callback(_on_recovery_done)

    def _store_recovered(self, entry: _RecoveredDictation) -> None:
        self._prune_recovered()
        self._recovered[entry.dictation_id] = entry
        self._recovered.move_to_end(entry.dictation_id)
        while len(self._recovered) > self._max_recovered:
            self._recovered.popitem(last=False)

    def _prune_recovered(self) -> None:
        cutoff = time.monotonic() - self._recovery_ttl_s
        stale = [
            key for key, entry in self._recovered.items() if entry.finished_at < cutoff
        ]
        for key in stale:
            self._recovered.pop(key, None)

    def _cache_blob_transcript(
        self, client_id: str, text: str, duration_ms: int
    ) -> None:
        self._prune_blob_cache()
        self._blob_cache[client_id] = _CachedBlobTranscript(
            text=text, duration_ms=duration_ms, cached_at=time.monotonic()
        )
        self._blob_cache.move_to_end(client_id)
        while len(self._blob_cache) > self._max_blob_cache:
            self._blob_cache.popitem(last=False)

    def _prune_blob_cache(self) -> None:
        cutoff = time.monotonic() - self._blob_cache_ttl_s
        stale = [
            key for key, entry in self._blob_cache.items() if entry.cached_at < cutoff
        ]
        for key in stale:
            self._blob_cache.pop(key, None)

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


def _optional_str(params: dict[str, Any], key: str) -> str | None:
    value = params.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    trimmed = value.strip()
    return trimmed or None


def _rpc_error(req_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": req_id, "error": {"code": code, "message": message}}

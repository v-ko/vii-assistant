"""Recording and transcription procedures.

This is the consumer/policy layer: it controls recording and delivers
transcription output to the active application.
"""

from __future__ import annotations

import asyncio
import logging
import time

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication

from assistant.facade import vii
from assistant.services.input_control import send_paste_shortcut
from assistant.services.transcription_lock import transcription_lock
from assistant.utils.notifications import notify_user

log = logging.getLogger(__name__)

# Module-level state for the running transcription task
_active_task: asyncio.Task | None = None
_chunk_queue: asyncio.Queue[tuple[np.ndarray, float] | None] | None = None
_recording_start_unix: float = 0.0  # Unix time when recording started
# Pending snippet descriptions: (recording_relative_time, Task[str])
_pending_snippets: list[tuple[float, asyncio.Task]] = []


def toggle_recording() -> None:
    """Toggle recording on/off. Entry point from route/hotkey."""
    global _active_task, _chunk_queue, _recording_start_unix, _pending_snippets

    rec = vii.audio_recording_service

    if rec.is_recording:
        # Stop recording — rec.stop() emits the final chunk and then `recording_stopped`,
        # which enqueues the end-of-stream sentinel for both manual stop and cap-reached paths.
        rec.stop()
        return

    # Disallow starting if a transcription is still running or the phone holds the lock
    if _active_task is not None and not _active_task.done():
        log.warning("Transcription still in progress, cannot start new recording")
        return
    if not transcription_lock.acquire("desktop"):
        log.warning(
            "Transcription lock held by %s, cannot start desktop recording",
            transcription_lock.owner,
        )
        _notify_error("Phone dictation is currently active")
        return

    # Start recording and kick off the transcription procedure
    queue: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue()
    _chunk_queue = queue
    _pending_snippets = []

    # Connect signals BEFORE start() so we don't miss early data or start errors
    rec.chunk_ready.connect(_on_chunk_ready)
    rec.recording_stopped.connect(_on_recording_stopped)
    rec.recording_error.connect(_on_recording_error)
    rec.start()

    if not rec.is_recording:
        log.error("Recording failed to start")
        _on_recording_error("Could not start audio recording.")
        _on_recording_stopped()
        _chunk_queue = None
        transcription_lock.release("desktop")
        return

    _recording_start_unix = time.time()
    _active_task = asyncio.ensure_future(_transcribe_to_ydotool(queue))
    _active_task.add_done_callback(_log_task_result)
    log.info("Transcription task started")


def _log_task_result(task: asyncio.Task) -> None:
    """Log unhandled exceptions from the transcription task."""
    if task.cancelled():
        log.info("Transcription task was cancelled")
    elif exc := task.exception():
        log.error("Transcription task failed: %s", exc, exc_info=exc)
    else:
        log.info("Transcription task completed normally")


def _on_chunk_ready(audio_int16: np.ndarray, chunk_start_time: float) -> None:
    """Bridge Qt signal to asyncio queue."""
    global _chunk_queue
    if _chunk_queue is not None:
        log.info(
            "Chunk received: start=%.1fs, samples=%d, queuing",
            chunk_start_time,
            len(audio_int16) if audio_int16 is not None else 0,
        )
        _chunk_queue.put_nowait((audio_int16, chunk_start_time))
    else:
        log.warning("Chunk received but no queue available")


def _on_recording_stopped() -> None:
    """Enqueue the end-of-stream sentinel and disconnect signals after recording stops."""
    global _chunk_queue
    if _chunk_queue is not None:
        _chunk_queue.put_nowait(None)
        _chunk_queue = None

    rec = vii.audio_recording_service

    def _disconnect():
        try:
            rec.chunk_ready.disconnect(_on_chunk_ready)
        except (RuntimeError, TypeError):
            pass
        try:
            rec.recording_stopped.disconnect(_on_recording_stopped)
        except (RuntimeError, TypeError):
            pass
        try:
            rec.recording_error.disconnect(_on_recording_error)
        except (RuntimeError, TypeError):
            pass

    QTimer.singleShot(0, _disconnect)


def _on_recording_error(message: str) -> None:
    """Notify the user when audio capture cannot start or fails mid-recording."""
    notify_user("VII Recording Error", message[:240], level="error")


# When True, transcription output is pasted chunk-by-chunk as it arrives.
# When False, all output is buffered and pasted once when recording stops.
PASTE_INCREMENTALLY = False


async def _transcribe_to_ydotool(
    queue: asyncio.Queue[tuple[np.ndarray, float] | None],
) -> None:
    """Transcribe queued audio and paste text into the active application."""
    global _chunk_queue, _pending_snippets

    orch = vii.transcription_orchestrator

    try:
        async for text_segment in orch.run(queue):
            if text_segment:
                if PASTE_INCREMENTALLY:
                    log.info("Got text segment (%d chars), pasting", len(text_segment))
                    _paste_text(text_segment)
                else:
                    log.info(
                        "Got text segment (%d chars), buffering", len(text_segment)
                    )

        # Build final output using word timestamps for snippet insertion
        if not PASTE_INCREMENTALLY:
            full_text = await _build_final_output(orch)
            if full_text:
                log.info("Pasting final output (%d chars)", len(full_text))
                _paste_text(full_text)

        log.info("Transcription loop finished normally")
    except Exception as exc:
        log.error("Transcription failed: %s", exc, exc_info=True)
        _notify_error(str(exc))
    finally:
        _chunk_queue = None
        _pending_snippets = []
        transcription_lock.release("desktop")


async def _build_final_output(orch) -> str:
    """Build the final text output, interleaving transcription with snippet descriptions.

    Uses word-level timestamps from the stitched transcription result to insert
    snippet descriptions at the correct positions.
    """
    result = orch.last_result
    if result is None:
        return ""

    # Await all pending snippet descriptions
    resolved_snippets: list[tuple[float, str]] = []
    for rel_time, task in _pending_snippets:
        try:
            description = await task
            if description:
                resolved_snippets.append((rel_time, description))
        except Exception as exc:
            log.error("Snippet description task failed: %s", exc)

    if not resolved_snippets:
        return result.text

    resolved_snippets.sort(key=lambda x: x[0])

    # Build output by interleaving words and snippet descriptions
    words = result.words
    if not words:
        # No word timestamps — just prepend/append descriptions
        parts = [desc for _, desc in resolved_snippets]
        parts.append(result.text)
        return "".join(parts)

    output_parts: list[str] = []
    current_words: list[str] = []
    snippet_idx = 0

    for word in words:
        # Insert any snippets that belong before this word
        while (
            snippet_idx < len(resolved_snippets)
            and resolved_snippets[snippet_idx][0] <= word.start
        ):
            # Flush accumulated words
            if current_words:
                output_parts.append(" ".join(current_words))
                current_words = []
            output_parts.append(resolved_snippets[snippet_idx][1])
            snippet_idx += 1
        current_words.append(word.word)

    # Flush remaining words
    if current_words:
        output_parts.append(" ".join(current_words))

    # Append any remaining snippets after all words
    while snippet_idx < len(resolved_snippets):
        output_parts.append(resolved_snippets[snippet_idx][1])
        snippet_idx += 1

    return "".join(output_parts)


def _paste_text(text: str) -> None:
    """Insert text at cursor via clipboard + synthetic Ctrl+V.

    Saves/restores previous clipboard to avoid polluting clipboard managers.
    """
    clipboard = QGuiApplication.clipboard()
    prev = clipboard.text()
    clipboard.setText(text)
    send_paste_shortcut()

    # Restore previous clipboard after a short delay
    QTimer.singleShot(500, lambda: clipboard.setText(prev))


def _notify_error(message: str) -> None:
    """Send desktop notification about transcription failure."""
    notify_user("VII Transcription Error", message[:200], level="error")

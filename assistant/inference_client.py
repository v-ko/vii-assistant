"""HTTP client for the VII inference server."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Callable

import httpx
import sivkit

from assistant.constants import INFERENCE_HTTP_BASE

if TYPE_CHECKING:
    from assistant.components.terminal_window.view_state import TerminalViewState

log = logging.getLogger(__name__)


class InferenceServerClient:
    """Thin HTTP client for the inference server.

    Owns the base URL and the live server status (connection + model state),
    exposed as plain attributes. A service-owned poll loop keeps the status
    fresh; a wired callback notifies a projector on every change.
    """

    def __init__(
        self,
        base_url: str = INFERENCE_HTTP_BASE,
        *,
        poll_interval: float = 3.0,
    ) -> None:
        self.base_url = base_url
        self.poll_interval = poll_interval
        # Live status (source of truth — projected to the view state).
        self.connected: bool = False
        self.model_state: str = "unknown"
        self.model_key: str = ""
        self.pytorch_available: bool = True
        self._on_status_changed: Callable[[], None] | None = None
        # Optional GUI dependency: when set, polling is skipped while the
        # terminal window is hidden (avoids spamming /status for the regular
        # app). Headless runs leave this None and always poll.
        self._terminal_state: TerminalViewState | None = None
        self._polling: bool = False
        # Monotonic timestamp of the last successful inference — a recent one
        # already proves the server is live, so we skip the redundant poll.
        self._last_inference_at: float = float("-inf")

    @property
    def ws_url(self) -> str:
        return (
            self.base_url.replace("http://", "ws://", 1).replace(
                "https://", "wss://", 1
            )
            + "/ws/context"
        )

    @property
    def host_display(self) -> str:
        return self.base_url.split("://", 1)[-1]

    # ── Status (connection + model) ──────────────────────────────

    def set_on_status_changed(self, callback: Callable[[], None]) -> None:
        """Wire a callback fired on the main thread after each status update."""
        self._on_status_changed = callback

    def _set_status(
        self,
        connected: bool,
        model_state: str,
        model_key: str,
        *,
        pytorch_available: bool | None = None,
    ) -> None:
        self.connected = connected
        self.model_state = model_state
        self.model_key = model_key
        if pytorch_available is not None:
            self.pytorch_available = pytorch_available
        if self._on_status_changed is not None:
            self._on_status_changed()

    async def check_status(self) -> None:
        """Fetch /status and update the live status attributes."""
        url = f"{self.base_url}/status"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
            model_info = data.get("model", {})
            caps = data.get("capabilities")
            pytorch_ok = (
                bool(caps.get("pytorch"))
                if isinstance(caps, dict) and "pytorch" in caps
                else True
            )
            self._set_status(
                True,
                model_info.get("state", "unknown"),
                model_info.get("model_key") or "",
                pytorch_available=pytorch_ok,
            )
        except Exception:
            self._set_status(False, "unknown", "")

    async def load_model(self, model_key: str) -> None:
        """Load (POST) or unload (DELETE) a model and update the status."""
        url = f"{self.base_url}/model"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                if model_key == "none":
                    resp = await client.delete(url)
                else:
                    resp = await client.post(url, json={"model_key": model_key})
                resp.raise_for_status()
                data = resp.json()
            model_info = data.get("model", {})
            self._set_status(
                True,
                model_info.get("state", "unknown"),
                model_info.get("model_key") or "",
            )
        except Exception:
            self._set_status(False, "unknown", "")

    def start_status_polling(self, interval: float | None = None) -> None:
        """Start the service-owned poll loop (idempotent).

        Deferred onto the main loop so it is safe to call during init,
        before the asyncio loop is running. Defaults to ``poll_interval``.
        """
        if self._polling:
            return
        self._polling = True
        interval = self.poll_interval if interval is None else interval
        sivkit.call_delayed(lambda: asyncio.ensure_future(self._poll_loop(interval)), 0)

    def set_terminal_state(self, terminal_state: "TerminalViewState") -> None:
        """Inject the GUI terminal state so polling can pause when it's hidden."""
        self._terminal_state = terminal_state

    async def _poll_loop(self, interval: float) -> None:
        while True:
            terminal_open = self._terminal_state is None or self._terminal_state.visible
            recent_inference = time.monotonic() - self._last_inference_at < interval
            if terminal_open and not recent_inference:
                await self.check_status()
            await asyncio.sleep(interval)

    # ── Context debug ────────────────────────────────────────────

    async def get_context_debug(self, focus_mode: str) -> str:
        """Fetch context debug info and format it for display.

        The server returns structured messages with image metadata.
        This method formats them into readable text, reducing images to
        summary lines.
        """
        url = f"{self.base_url}/context/{focus_mode}"
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()

        if data.get("status") == "error":
            return data.get("error_message", "Unknown error")

        prompt = data.get("prompt", "")
        messages = data.get("messages", [])
        image_count = data.get("image_count", 0)

        # Format messages for display, replacing images with summaries
        parts: list[str] = []
        if prompt:
            parts.append(prompt)
        elif messages:
            parts.append(self._format_messages(messages))

        return "\n".join(parts) if parts else "(empty context)"

    @staticmethod
    def _format_messages(messages: list[dict]) -> str:
        """Format structured messages into readable debug text."""
        lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "?")
            lines.append(f"[{role}]")
            for part in msg.get("content", []):
                if part.get("type") == "text":
                    lines.append(part.get("text", ""))
                elif part.get("type") == "image":
                    w = part.get("width", "?")
                    h = part.get("height", "?")
                    lines.append(f"  [image {w}x{h}]")
            lines.append("")
        return "\n".join(lines)

    # ── Inference ─────────────────────────────────────────────────

    async def infer(
        self,
        context_data: list[dict[str, Any]],
        generation_params: dict[str, Any] | None = None,
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """POST to /infer with context_data and optional generation_params.

        Returns the parsed JSON response dict.
        Raises on HTTP errors.
        """
        body: dict[str, Any] = {"context_data": context_data}
        if generation_params:
            body["generation_params"] = generation_params

        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self.base_url}/infer", json=body)
            resp.raise_for_status()
            result = resp.json()
        self._last_inference_at = time.monotonic()
        return result

    # ── Managed models (download + active per task) ──────────────

    @staticmethod
    def _raise_for_json_error(resp: httpx.Response) -> dict[str, Any]:
        """Parse JSON body and raise RuntimeError with server's error_message on HTTP error."""
        try:
            data = resp.json()
        except Exception:  # noqa: BLE001
            data = None
        if resp.status_code >= 400:
            msg = (
                data.get("error_message")
                if isinstance(data, dict) and data.get("error_message")
                else resp.text or resp.reason_phrase
            )
            raise RuntimeError(f"Inference server error ({resp.status_code}): {msg}")
        if not isinstance(data, dict):
            raise RuntimeError("Invalid JSON response from inference server")
        return data

    async def fetch_models(self, *, task: str | None = None) -> dict[str, Any]:
        """GET /models (optionally filtered by *task*)."""
        params = {"task": task} if task else None
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/models", params=params)
        return self._raise_for_json_error(resp)

    async def download_model(self, model_key: str) -> dict[str, Any]:
        """POST /models/{model_key}/download to begin an asynchronous download."""
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(f"{self.base_url}/models/{model_key}/download")
        return self._raise_for_json_error(resp)

    async def cancel_model_download(self, model_key: str) -> dict[str, Any]:
        """DELETE /models/{model_key}/download to cancel an in-progress download."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.delete(f"{self.base_url}/models/{model_key}/download")
        return self._raise_for_json_error(resp)

    async def delete_model(
        self, model_key: str, *, force: bool = False
    ) -> dict[str, Any]:
        """DELETE /models/{model_key} to remove cached model files."""
        params = {"force": "true"} if force else None
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.delete(
                f"{self.base_url}/models/{model_key}", params=params
            )
        return self._raise_for_json_error(resp)

    async def set_active_task_model(
        self, task: str, model_key: str | None
    ) -> dict[str, Any]:
        """POST /tasks/{task}/active to activate/load (or unload) a downloaded model."""
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self.base_url}/tasks/{task}/active",
                json={"model_key": model_key},
            )
        return self._raise_for_json_error(resp)

    # ── Managed runtimes (e.g. Windows Vulkan llama-server) ──────

    async def fetch_runtime(self, name: str = "llama-server") -> dict[str, Any]:
        """GET /runtimes/{name} to inspect runtime availability and download progress."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{self.base_url}/runtimes/{name}")
        return self._raise_for_json_error(resp)

    async def download_runtime(self, name: str = "llama-server") -> dict[str, Any]:
        """POST /runtimes/{name}/download to start downloading a managed runtime."""
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(f"{self.base_url}/runtimes/{name}/download")
        return self._raise_for_json_error(resp)

    async def cancel_runtime_download(
        self, name: str = "llama-server"
    ) -> dict[str, Any]:
        """DELETE /runtimes/{name}/download to cancel an in-progress runtime download."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.delete(f"{self.base_url}/runtimes/{name}/download")
        return self._raise_for_json_error(resp)

    async def delete_runtime(self, name: str = "llama-server") -> dict[str, Any]:
        """DELETE /runtimes/{name} to remove a managed runtime installation."""
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.delete(f"{self.base_url}/runtimes/{name}")
        return self._raise_for_json_error(resp)

    # ── Transcription ────────────────────────────────────────────

    @property
    def transcribe_url(self) -> str:
        return f"{self.base_url}/transcribe"

    async def transcribe(
        self,
        audio_b64: str,
        sample_rate: int = 16000,
        model_type: str | None = None,
        *,
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """POST to /transcribe with base64-encoded audio.

        When *model_type* is omitted, the inference server uses its active ASR model.
        If *client* is provided it is reused (useful for batch/streaming
        scenarios); otherwise a fresh client is created per call.

        Returns the parsed JSON response dict.
        Raises on HTTP errors or server-reported errors.
        """
        payload: dict[str, Any] = {
            "sample_rate": sample_rate,
            "audio_b64": audio_b64,
        }
        if model_type is not None:
            payload["model_type"] = model_type

        if client is not None:
            resp = await client.post(self.transcribe_url, json=payload)
        else:
            async with httpx.AsyncClient(timeout=timeout) as c:
                resp = await c.post(self.transcribe_url, json=payload)

        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "success":
            error_msg = data.get("error_message", "Unknown server error")
            raise RuntimeError(f"Transcription server error: {error_msg}")

        return data

    # ── Text-to-speech ───────────────────────────────────────────

    @property
    def tts_url(self) -> str:
        return f"{self.base_url}/tts"

    @property
    def tts_stream_url(self) -> str:
        return f"{self.base_url}/tts/stream"

    async def synthesize_speech(
        self,
        text: str,
        *,
        voice: str = "alba",
        speed: float = 1.0,
        lang_code: str = "a",
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """POST to /tts and return base64 PCM16 audio + word timings."""
        payload = {
            "text": text,
            "voice": voice,
            "speed": speed,
            "lang_code": lang_code,
        }
        if client is not None:
            resp = await client.post(self.tts_url, json=payload)
        else:
            async with httpx.AsyncClient(timeout=timeout) as c:
                resp = await c.post(self.tts_url, json=payload)

        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "success":
            error_msg = data.get("error_message", "Unknown TTS server error")
            raise RuntimeError(f"TTS server error: {error_msg}")
        return data

    async def synthesize_speech_stream(
        self,
        text: str,
        *,
        voice: str = "alba",
        speed: float = 1.0,
        lang_code: str = "a",
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """POST to /tts/stream and yield NDJSON chunk dicts as they arrive."""
        payload = {
            "text": text,
            "voice": voice,
            "speed": speed,
            "lang_code": lang_code,
        }

        async def _read_stream(
            http_client: httpx.AsyncClient,
        ) -> AsyncIterator[dict[str, Any]]:
            async with http_client.stream(
                "POST", self.tts_stream_url, json=payload, timeout=timeout
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    try:
                        err = json.loads(body.decode("utf-8"))
                        msg = err.get("error_message") or resp.reason_phrase
                    except Exception:  # noqa: BLE001
                        msg = (
                            body.decode("utf-8", errors="replace") or resp.reason_phrase
                        )
                    raise RuntimeError(f"TTS stream error ({resp.status_code}): {msg}")
                async for line in resp.aiter_lines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    event = json.loads(stripped)
                    ev_type = event.get("type")
                    if ev_type == "error":
                        raise RuntimeError(
                            f"TTS stream error: {event.get('error_message', 'Unknown error')}"
                        )
                    if ev_type == "chunk":
                        yield event
                    elif ev_type == "done":
                        break

        if client is not None:
            async for chunk in _read_stream(client):
                yield chunk
        else:
            async with httpx.AsyncClient(timeout=timeout) as c:
                async for chunk in _read_stream(c):
                    yield chunk

"""End-to-end ACP stdio workflow test for `vii-acp`."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import acp
import acp.schema as s
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeViiInference:
    """Minimal loopback server implementing /v1/models and streaming /v1/chat/completions."""

    def __init__(self) -> None:
        self.port = _free_port()
        self.received_payloads: list[dict[str, Any]] = []
        self._app = FastAPI()
        self._register_routes()
        self._server = uvicorn.Server(
            uvicorn.Config(
                self._app, host="127.0.0.1", port=self.port, log_level="error"
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def _register_routes(self) -> None:
        @self._app.get("/v1/models")
        async def list_models():
            return JSONResponse(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "qwen4_35b_a3b_gguf",
                            "object": "model",
                            "created": 0,
                            "owned_by": "vii-inference",
                        }
                    ],
                }
            )

        @self._app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            body = await request.json()
            self.received_payloads.append(body)
            model = body["model"]

            async def sse():
                chunks = [
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "reasoning_content": "Thinking briefly.",
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "Hello from Vii!"},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 42,
                            "completion_tokens": 12,
                            "total_tokens": 54,
                        },
                    },
                ]
                for chunk in chunks:
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

    def __enter__(self) -> _FakeViiInference:
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("Fake inference server failed to start")
            time.sleep(0.02)
        return self

    def __exit__(self, *args: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


class _RecordingClient(acp.Client):
    def __init__(self) -> None:
        self.updates: list[Any] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append((session_id, update))


def test_vii_acp_stdio_workflow(tmp_path: Path) -> None:
    """Spawn `python -m assistant.acp` over real stdio and exercise the full chat lifecycle."""

    async def _run() -> None:
        with _FakeViiInference() as fake:
            env = dict(os.environ)
            env["HOME"] = str(tmp_path)
            env["VII_INFERENCE_URL"] = f"http://127.0.0.1:{fake.port}"
            client = _RecordingClient()

            async with acp.spawn_agent_process(
                client,
                sys.executable,
                "-m",
                "assistant.acp",
                env=env,
            ) as (conn, _proc):
                # 1. Initialize handshake advertises load_session and image input.
                init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
                assert init.agent_info is not None
                assert init.agent_info.name == "vii-acp"
                assert init.agent_capabilities is not None
                assert init.agent_capabilities.load_session is True

                # 2. New session advertises discovered model via config_options + chat mode.
                created = await conn.new_session(cwd=str(tmp_path))
                assert created.modes is not None
                assert created.modes.current_mode_id == "chat"
                model_opt = next(
                    opt for opt in (created.config_options or []) if opt.id == "model"
                )
                assert model_opt.current_value == "qwen4_35b_a3b_gguf"

                # 3. Prompt passes text through verbatim and streams thought + text + usage.
                prompt_text = "Say hi"
                resp = await conn.prompt(
                    session_id=created.session_id,
                    prompt=[s.TextContentBlock(type="text", text=prompt_text)],
                )
                assert resp.stop_reason == "end_turn"
                assert (
                    fake.received_payloads[-1]["messages"][-1]["content"] == prompt_text
                )

                update_types = [
                    getattr(u, "session_update", type(u).__name__)
                    for _, u in client.updates
                ]
                assert "agent_thought_chunk" in update_types
                assert "agent_message_chunk" in update_types
                assert "usage_update" in update_types

            # 4. Restarting the subprocess and calling load_session replays persisted history.
            client2 = _RecordingClient()
            async with acp.spawn_agent_process(
                client2,
                sys.executable,
                "-m",
                "assistant.acp",
                env=env,
            ) as (conn2, _proc2):
                await conn2.initialize(protocol_version=acp.PROTOCOL_VERSION)
                loaded = await conn2.load_session(
                    cwd=str(tmp_path), session_id=created.session_id
                )
                assert loaded is not None
                replayed_types = [
                    getattr(u, "session_update", type(u).__name__)
                    for _, u in client2.updates
                ]
                assert "user_message_chunk" in replayed_types
                assert "agent_thought_chunk" in replayed_types
                assert "agent_message_chunk" in replayed_types

    asyncio.run(_run())

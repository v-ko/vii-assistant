"""Workflow tests for the OpenAI-compatible proxy on vii-inference."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from assistant.inference.llama_model_proxy import LlamaModelProxy
from assistant.inference.openai_api import (
    OPENAI_EXPOSED_MODELS,
    router as openai_router,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeLlamaServer:
    """Minimal loopback HTTP server mimicking llama-server's /v1 endpoints."""

    def __init__(self) -> None:
        self.port = _free_port()
        self.received_payloads: list[dict[str, Any]] = []
        self.next_error: tuple[int, dict[str, Any]] | None = None
        self._app = FastAPI()
        self._register_routes()
        self._server = uvicorn.Server(
            uvicorn.Config(
                self._app,
                host="127.0.0.1",
                port=self.port,
                log_level="error",
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def _register_routes(self) -> None:
        @self._app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            body = await request.json()
            self.received_payloads.append(body)

            if self.next_error is not None:
                status, err_body = self.next_error
                self.next_error = None
                return JSONResponse(status_code=status, content=err_body)

            if body.get("stream"):

                async def sse():
                    chunks = [
                        {
                            "id": "chatcmpl-1",
                            "object": "chat.completion.chunk",
                            "model": body["model"],
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": "Hello"},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": "chatcmpl-1",
                            "object": "chat.completion.chunk",
                            "model": body["model"],
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": " world"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 5,
                                "completion_tokens": 2,
                                "total_tokens": 7,
                            },
                        },
                    ]
                    for chunk in chunks:
                        yield f"data: {json.dumps(chunk)}\n\n".encode()
                    yield b"data: [DONE]\n\n"

                return StreamingResponse(sse(), media_type="text/event-stream")

            return JSONResponse(
                content={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": '{"path":"a.py"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            )

    def __enter__(self) -> _FakeLlamaServer:
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("Fake llama-server failed to start")
            time.sleep(0.02)
        return self

    def __exit__(self, *args: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


def _make_app(backend: Any) -> FastAPI:
    app = FastAPI()
    app.state.backend = backend
    app.include_router(openai_router)
    return app


def test_openai_model_listing_and_gating() -> None:
    async def _run() -> None:
        exposed = OPENAI_EXPOSED_MODELS[0]
        proxy = LlamaModelProxy(port=1)  # unloaded
        app = _make_app(proxy)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # List models advertises only the single exposed model.
            resp = await client.get("/v1/models")
            assert resp.status_code == 200
            data = resp.json()
            assert data["object"] == "list"
            assert [m["id"] for m in data["data"]] == [exposed]

            # Retrieve works for the exposed model and 404s for others.
            assert (await client.get(f"/v1/models/{exposed}")).status_code == 200
            missing = await client.get("/v1/models/gemma4_e4b_gguf")
            assert missing.status_code == 404
            assert missing.json()["error"]["code"] == "model_not_found"

            # Chat completions rejects unexposed models with 404 model_not_found.
            bad_model = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3_vl_4b",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert bad_model.status_code == 404
            assert bad_model.json()["error"]["code"] == "model_not_found"

            # Unloaded exposed model returns 503 and does NOT trigger auto-load.
            unloaded = await client.post(
                "/v1/chat/completions",
                json={
                    "model": exposed,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert unloaded.status_code == 503
            assert unloaded.json()["error"]["code"] == "model_not_loaded"
            assert proxy.state == "unloaded"

            # Different model loaded in LlamaModelProxy still returns 503 without switching.
            proxy._state = "loaded"
            proxy._model_key = "gemma4_e4b_gguf"
            wrong_active = await client.post(
                "/v1/chat/completions",
                json={
                    "model": exposed,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert wrong_active.status_code == 503
            assert wrong_active.json()["error"]["code"] == "model_not_loaded"
            assert proxy.current_model_key == "gemma4_e4b_gguf"

    asyncio.run(_run())


def test_openai_chat_completions_passthrough_streaming_and_errors() -> None:
    async def _run() -> None:
        exposed = OPENAI_EXPOSED_MODELS[0]
        with _FakeLlamaServer() as upstream:
            proxy = LlamaModelProxy(port=upstream.port, host="127.0.0.1")
            proxy._state = "loaded"
            proxy._model_key = exposed
            app = _make_app(proxy)

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                # Non-streaming tool-calling request forwards tools/tool_choice verbatim.
                tool_req = {
                    "model": exposed,
                    "messages": [{"role": "user", "content": "read a.py"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"path": {"type": "string"}},
                                },
                            },
                        }
                    ],
                    "tool_choice": "auto",
                }
                resp = await client.post("/v1/chat/completions", json=tool_req)
                assert resp.status_code == 200
                body = resp.json()
                assert (
                    body["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
                    == "read_file"
                )
                assert upstream.received_payloads[-1] == tool_req

                # Streaming SSE request preserves chunks, usage, and [DONE].
                stream_req = {
                    "model": exposed,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                async with client.stream(
                    "POST", "/v1/chat/completions", json=stream_req
                ) as sresp:
                    assert sresp.status_code == 200
                    assert sresp.headers["content-type"].startswith("text/event-stream")
                    raw = (await sresp.aread()).decode()
                assert "Hello" in raw and " world" in raw
                assert '"total_tokens": 7' in raw
                assert "data: [DONE]" in raw

                # Upstream 400 on a streaming request propagates 400 (not 200 OK).
                upstream.next_error = (
                    400,
                    {
                        "error": {
                            "message": "exceed_context_size_error",
                            "type": "exceed_context_size_error",
                        }
                    },
                )
                err_resp = await client.post("/v1/chat/completions", json=stream_req)
                assert err_resp.status_code == 400
                assert (
                    err_resp.json()["error"]["message"] == "exceed_context_size_error"
                )

    asyncio.run(_run())

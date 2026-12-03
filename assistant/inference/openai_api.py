"""OpenAI-compatible HTTP proxy routes for the VII inference server.

Exposes only the explicitly allowlisted model(s) over ``/v1/models``,
``/v1/models/{model_id}``, ``/v1/chat/completions``, and ``/v1/completions`` by
forwarding requests to the already-loaded ``LlamaModelProxy`` (``llama-server``)
without auto-loading or switching models.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from assistant.inference.llama_model_proxy import LlamaModelProxy
from assistant.model_configs import MODEL_SPECS

log = logging.getLogger(__name__)

# Only models listed here are advertised and served on /v1/*.
OPENAI_EXPOSED_MODELS: tuple[str, ...] = ("qwen3_6_35b_a3b_gguf",)

# Read timeout covers prompt prefill + gap between SSE chunks (or full
# non-streaming generation).
_OPENAI_PROXY_TIMEOUT = httpx.Timeout(
    connect=10.0,
    read=300.0,
    write=30.0,
    pool=10.0,
)

router = APIRouter(prefix="/v1", tags=["openai"])


def _openai_error(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
    )


def _model_card(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": "vii-inference",
    }


def _exposed_model_ids() -> list[str]:
    return [m for m in OPENAI_EXPOSED_MODELS if m in MODEL_SPECS]


@router.get("/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [_model_card(m) for m in _exposed_model_ids()],
    }


@router.get("/models/{model_id:path}")
async def retrieve_model(model_id: str) -> Response:
    if model_id not in _exposed_model_ids():
        return _openai_error(
            404,
            f"The model '{model_id}' does not exist",
            param="model",
            code="model_not_found",
        )
    return JSONResponse(content=_model_card(model_id))


async def _proxy_completion(request: Request, upstream_path: str) -> Response:
    try:
        payload = await request.json()
    except Exception:
        return _openai_error(400, "Request body must be valid JSON")

    if not isinstance(payload, dict):
        return _openai_error(400, "Request body must be a JSON object")

    model = payload.get("model")
    if not isinstance(model, str) or not model.strip():
        return _openai_error(
            400,
            "Field 'model' is required",
            param="model",
            code="missing_model",
        )

    if model not in _exposed_model_ids():
        return _openai_error(
            404,
            f"The model '{model}' does not exist",
            param="model",
            code="model_not_found",
        )

    backend = getattr(request.app.state, "backend", None)
    if (
        not isinstance(backend, LlamaModelProxy)
        or backend.state != "loaded"
        or backend.current_model_key != model
    ):
        active_key = getattr(backend, "current_model_key", None)
        state = getattr(backend, "state", "unloaded")
        if state == "loading":
            detail = f"Model '{model}' is not ready (backend state: loading)"
        elif active_key and active_key != model:
            detail = (
                f"Model '{model}' is not loaded "
                f"(currently loaded: '{active_key}'; auto-load is disabled)"
            )
        else:
            detail = f"Model '{model}' is not loaded (auto-load is disabled)"
        return _openai_error(
            503,
            detail,
            error_type="server_error",
            code="model_not_loaded",
        )

    upstream_url = f"{backend.base_url}{upstream_path}"
    stream = bool(payload.get("stream", False))

    if not stream:
        try:
            async with httpx.AsyncClient(timeout=_OPENAI_PROXY_TIMEOUT) as client:
                upstream_resp = await client.post(upstream_url, json=payload)
        except httpx.TimeoutException as exc:
            return _openai_error(
                504,
                f"Upstream inference timed out: {exc}",
                error_type="server_error",
                code="upstream_timeout",
            )
        except httpx.HTTPError as exc:
            return _openai_error(
                502,
                f"Upstream inference error: {exc}",
                error_type="server_error",
                code="upstream_error",
            )

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    client = httpx.AsyncClient(timeout=_OPENAI_PROXY_TIMEOUT)
    try:
        upstream_req = client.build_request("POST", upstream_url, json=payload)
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.TimeoutException as exc:
        await client.aclose()
        return _openai_error(
            504,
            f"Upstream inference timed out: {exc}",
            error_type="server_error",
            code="upstream_timeout",
        )
    except httpx.HTTPError as exc:
        await client.aclose()
        return _openai_error(
            502,
            f"Upstream inference error: {exc}",
            error_type="server_error",
            code="upstream_error",
        )

    if upstream_resp.status_code >= 400:
        try:
            body = await upstream_resp.aread()
            media_type = upstream_resp.headers.get("content-type", "application/json")
        finally:
            await upstream_resp.aclose()
            await client.aclose()
        return Response(
            content=body,
            status_code=upstream_resp.status_code,
            media_type=media_type,
        )

    async def _iter_stream() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream_resp.aiter_bytes():
                if chunk:
                    yield chunk
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            log.warning("OpenAI proxy stream interrupted: %s", exc)
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        _iter_stream(),
        status_code=upstream_resp.status_code,
        media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/completions")
async def chat_completions(request: Request) -> Response:
    return await _proxy_completion(request, "/v1/chat/completions")


@router.post("/completions")
async def completions(request: Request) -> Response:
    return await _proxy_completion(request, "/v1/completions")

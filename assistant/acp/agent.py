"""Minimal chat-mode ACP agent backed directly by httpx + vii-inference /v1."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

import acp
import acp.schema as acp_schema
import httpx

from assistant.acp.session_store import AcpSessionData, AcpSessionStore
from assistant.inference.openai_api import OPENAI_EXPOSED_MODELS
from assistant.model_configs import MODEL_SPECS
from assistant.paths import CONFIG_DIR

log = logging.getLogger(__name__)

DEFAULT_INFERENCE_URL = "http://127.0.0.1:8008"
DEFAULT_VII_CONFIG_PATH = CONFIG_DIR / "config.json"

CHAT_SYSTEM_PROMPT = (
    "You are Vii, a concise, helpful local assistant running on the user's machine. "
    "Answer clearly and directly in GitHub-flavored Markdown. "
    "You are currently in chat-only mode with no file or shell tools; "
    "if a task requires inspecting or editing files, say so rather than guessing."
)

_HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)


def resolve_inference_url(explicit_url: str | None = None) -> str:
    """Resolve vii-inference base URL (CLI arg > env > vii config.json > localhost)."""
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    env_url = os.environ.get("VII_INFERENCE_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    if DEFAULT_VII_CONFIG_PATH.is_file():
        try:
            data = json.loads(DEFAULT_VII_CONFIG_PATH.read_text(encoding="utf-8"))
            cfg_mode = str(data.get("inference_server_mode") or "").strip().lower()
            cfg_url = str(data.get("inference_server_url") or "").strip()
            if cfg_mode == "local":
                return DEFAULT_INFERENCE_URL
            if cfg_url:
                return cfg_url.rstrip("/")
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed reading %s: %s", DEFAULT_VII_CONFIG_PATH, exc)
    return DEFAULT_INFERENCE_URL


def _ctx_size_for_model(model_id: str) -> int:
    spec = MODEL_SPECS.get(model_id, {})
    args = spec.get("llama_cpp_args") or []
    for i, arg in enumerate(args):
        if arg in ("--ctx-size", "-c") and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except ValueError:
                pass
    return 32768


def _display_name_for_model(model_id: str) -> str:
    spec = MODEL_SPECS.get(model_id, {})
    return str(spec.get("display_name") or model_id)


def _prompt_blocks_to_openai_content(
    blocks: list[Any],
) -> str | list[dict[str, Any]]:
    """Convert ACP prompt blocks to an OpenAI `message.content` value."""
    text_parts: list[str] = []
    multimodal_parts: list[dict[str, Any]] = []
    has_media = False

    for block in blocks:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            text = getattr(block, "text", "") or ""
            if text:
                text_parts.append(text)
                multimodal_parts.append({"type": "text", "text": text})
        elif block_type == "image":
            raw_b64 = getattr(block, "data", "") or ""
            mime = getattr(block, "mime_type", None) or "image/png"
            if raw_b64:
                has_media = True
                multimodal_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{raw_b64}"},
                    }
                )
        elif block_type == "resource":
            res = getattr(block, "resource", None)
            res_text = getattr(res, "text", None) if res is not None else None
            if res_text:
                text_parts.append(res_text)
                multimodal_parts.append({"type": "text", "text": res_text})

    if has_media:
        return multimodal_parts
    return "\n\n".join(text_parts)


def _message_text_for_replay(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and part.get("text")
        )
    return ""


def _build_api_messages(
    system_prompt: str, history: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Convert stored session messages to clean OpenAI chat payloads."""
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})
    for msg in history:
        role = msg.get("role")
        if role not in ("user", "assistant", "tool"):
            continue
        clean: dict[str, Any] = {"role": role, "content": msg.get("content", "")}
        if role == "assistant" and msg.get("reasoning_content"):
            clean["reasoning_content"] = msg["reasoning_content"]
        out.append(clean)
    return out


class ViiAcpAgent(acp.Agent):
    """Minimal chat-only ACP agent talking directly to vii-inference /v1 via httpx."""

    def __init__(
        self,
        *,
        inference_url: str | None = None,
        session_store: AcpSessionStore | None = None,
        system_prompt: str = CHAT_SYSTEM_PROMPT,
    ) -> None:
        self._inference_url = resolve_inference_url(inference_url)
        self._store = session_store or AcpSessionStore()
        self._system_prompt = system_prompt
        self._conn: acp.Client | None = None
        self._sessions: dict[str, AcpSessionData] = {}
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cached_models: list[str] = list(OPENAI_EXPOSED_MODELS)

    def on_connect(self, conn: acp.Client) -> None:
        self._conn = conn

    async def _discover_models(self) -> list[str]:
        """Query vii-inference /v1/models, falling back to local config."""
        url = f"{self._inference_url}/v1/models"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json().get("data") or []
                    ids = [
                        str(item["id"])
                        for item in data
                        if isinstance(item, dict) and item.get("id")
                    ]
                    if ids:
                        self._cached_models = ids
                        return ids
        except Exception as exc:  # noqa: BLE001
            log.debug("Model discovery from %s failed: %s", url, exc)
        return list(self._cached_models)

    def _build_mode_state(self, mode_id: str = "chat") -> acp_schema.SessionModeState:
        return acp_schema.SessionModeState(
            current_mode_id=mode_id,
            available_modes=[
                acp_schema.SessionMode(
                    id="chat",
                    name="Chat",
                    description="Lean local chat without tools (~100 tok system prompt).",
                )
            ],
        )

    def _build_config_options(
        self, current_model: str, model_ids: list[str]
    ) -> list[acp_schema.SessionConfigOptionSelect]:
        ids = list(model_ids)
        if current_model and current_model not in ids:
            ids.insert(0, current_model)
        options = [
            acp_schema.SessionConfigSelectOption(
                value=mid,
                name=_display_name_for_model(mid),
                description=f"Local vii-inference model ({_ctx_size_for_model(mid):,} ctx)",
            )
            for mid in ids
        ]
        return [
            acp_schema.SessionConfigOptionSelect(
                id="model",
                name="Model",
                description="Model served by vii-inference",
                category="model",
                current_value=current_model,
                options=options,
            )
        ]

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: acp_schema.ClientCapabilities | None = None,
        client_info: acp_schema.Implementation | None = None,
        **kwargs: Any,
    ) -> acp_schema.InitializeResponse:
        await self._discover_models()
        return acp_schema.InitializeResponse(
            protocol_version=min(protocol_version, acp.PROTOCOL_VERSION),
            agent_info=acp_schema.Implementation(
                name="vii-acp",
                title="Vii Local (ACP)",
                version="0.1.0",
            ),
            agent_capabilities=acp_schema.AgentCapabilities(
                load_session=True,
                prompt_capabilities=acp_schema.PromptCapabilities(
                    image=True,
                    embedded_context=True,
                ),
            ),
            auth_methods=[],
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> acp_schema.NewSessionResponse:
        model_ids = await self._discover_models()
        selected_model = model_ids[0] if model_ids else "qwen4_35b_a3b_gguf"
        for opt in config_options or []:
            if getattr(opt, "config_id", None) == "model":
                val = getattr(opt, "value", None)
                if isinstance(val, str) and val.strip():
                    selected_model = val.strip()

        session_id = uuid.uuid4().hex
        session = AcpSessionData(
            session_id=session_id,
            cwd=cwd,
            model_id=selected_model,
            mode_id="chat",
        )
        self._sessions[session_id] = session
        self._store.save(session)

        return acp_schema.NewSessionResponse(
            session_id=session_id,
            modes=self._build_mode_state(session.mode_id),
            config_options=self._build_config_options(selected_model, model_ids),
        )

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> acp_schema.LoadSessionResponse | None:
        model_ids = await self._discover_models()
        session = self._sessions.get(session_id) or self._store.load(session_id)
        if session is None:
            default_model = model_ids[0] if model_ids else "qwen4_35b_a3b_gguf"
            session = AcpSessionData(
                session_id=session_id,
                cwd=cwd,
                model_id=default_model,
                mode_id="chat",
            )
            self._store.save(session)
        self._sessions[session_id] = session

        if self._conn is not None:
            for msg in session.messages:
                role = msg.get("role")
                if role == "user":
                    text = _message_text_for_replay(msg.get("content"))
                    if text:
                        await self._conn.session_update(
                            session_id=session_id,
                            update=acp_schema.UserMessageChunk(
                                content=acp_schema.TextContentBlock(
                                    type="text", text=text
                                )
                            ),
                        )
                elif role == "assistant":
                    reasoning = msg.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        await self._conn.session_update(
                            session_id=session_id,
                            update=acp_schema.AgentThoughtChunk(
                                content=acp_schema.TextContentBlock(
                                    type="text", text=reasoning
                                )
                            ),
                        )
                    text = _message_text_for_replay(msg.get("content"))
                    if text:
                        await self._conn.session_update(
                            session_id=session_id,
                            update=acp_schema.AgentMessageChunk(
                                content=acp_schema.TextContentBlock(
                                    type="text", text=text
                                )
                            ),
                        )

        return acp_schema.LoadSessionResponse(
            modes=self._build_mode_state(session.mode_id),
            config_options=self._build_config_options(session.model_id, model_ids),
        )

    async def set_session_mode(
        self, session_id: str, mode_id: str, **kwargs: Any
    ) -> acp_schema.SetSessionModeResponse | None:
        session = self._sessions.get(session_id) or self._store.load(session_id)
        if session is not None:
            session.mode_id = mode_id
            self._sessions[session_id] = session
            self._store.save(session)
        return acp_schema.SetSessionModeResponse()

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> acp_schema.SetSessionConfigOptionResponse | None:
        model_ids = await self._discover_models()
        session = self._sessions.get(session_id) or self._store.load(session_id)
        if session is None:
            raise acp.RequestError.invalid_params(
                {"reason": f"Unknown session_id: {session_id}"}
            )
        if config_id == "model" and isinstance(value, str) and value.strip():
            session.model_id = value.strip()
            self._sessions[session_id] = session
            self._store.save(session)
        return acp_schema.SetSessionConfigOptionResponse(
            config_options=self._build_config_options(session.model_id, model_ids)
        )

    async def prompt(
        self,
        session_id: str,
        prompt: list[Any],
        **kwargs: Any,
    ) -> acp_schema.PromptResponse:
        session = self._sessions.get(session_id) or self._store.load(session_id)
        if session is None:
            raise acp.RequestError.invalid_params(
                {"reason": f"Unknown session_id: {session_id}"}
            )
        self._sessions[session_id] = session

        user_content = _prompt_blocks_to_openai_content(prompt)
        if not user_content:
            return acp_schema.PromptResponse(stop_reason="end_turn")

        user_msg: dict[str, Any] = {"role": "user", "content": user_content}
        pending_history = [*session.messages, user_msg]
        payload: dict[str, Any] = {
            "model": session.model_id,
            "messages": _build_api_messages(self._system_prompt, pending_history),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        ctx_size = _ctx_size_for_model(session.model_id)
        endpoint = f"{self._inference_url}/v1/chat/completions"

        async def _run_turn() -> acp_schema.PromptResponse:
            thought_chunks: list[str] = []
            text_chunks: list[str] = []
            input_tokens = 0
            output_tokens = 0

            async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
                async with client.stream("POST", endpoint, json=payload) as resp:
                    if resp.status_code >= 400:
                        err_body = (await resp.aread()).decode(
                            "utf-8", errors="replace"
                        )
                        raise acp.RequestError.internal_error(
                            {
                                "status": resp.status_code,
                                "detail": err_body[:500],
                            }
                        )
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            input_tokens = int(
                                usage.get("prompt_tokens") or input_tokens
                            )
                            output_tokens = int(
                                usage.get("completion_tokens") or output_tokens
                            )

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        reasoning = delta.get("reasoning_content")
                        if isinstance(reasoning, str) and reasoning:
                            thought_chunks.append(reasoning)
                            if self._conn is not None:
                                await self._conn.session_update(
                                    session_id=session_id,
                                    update=acp_schema.AgentThoughtChunk(
                                        content=acp_schema.TextContentBlock(
                                            type="text", text=reasoning
                                        )
                                    ),
                                )

                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            text_chunks.append(content)
                            if self._conn is not None:
                                await self._conn.session_update(
                                    session_id=session_id,
                                    update=acp_schema.AgentMessageChunk(
                                        content=acp_schema.TextContentBlock(
                                            type="text", text=content
                                        )
                                    ),
                                )

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_chunks),
            }
            full_thought = "".join(thought_chunks)
            if full_thought:
                assistant_msg["reasoning_content"] = full_thought

            session.messages = [*pending_history, assistant_msg]
            self._store.save(session)

            total_tokens = input_tokens + output_tokens
            if self._conn is not None and total_tokens > 0:
                await self._conn.session_update(
                    session_id=session_id,
                    update=acp_schema.UsageUpdate(used=total_tokens, size=ctx_size),
                )

            return acp_schema.PromptResponse(
                stop_reason="end_turn",
                usage=acp_schema.Usage(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                ),
            )

        task = asyncio.create_task(_run_turn())
        self._active_tasks[session_id] = task
        try:
            return await task
        except asyncio.CancelledError:
            return acp_schema.PromptResponse(stop_reason="cancelled")
        finally:
            if self._active_tasks.get(session_id) is task:
                self._active_tasks.pop(session_id, None)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        task = self._active_tasks.get(session_id)
        if task is not None and not task.done():
            task.cancel()

    async def delete_session(
        self, session_id: str, **kwargs: Any
    ) -> acp_schema.DeleteSessionResponse:
        self._sessions.pop(session_id, None)
        self._store.delete(session_id)
        return acp_schema.DeleteSessionResponse()

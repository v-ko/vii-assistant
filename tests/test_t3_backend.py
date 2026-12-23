"""Workflow tests for T3Connection, T3Mapper, T3Backend, and Phase 4 integration."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI, Request as FastAPIRequest, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from sivkit.storage.in_memory_store import InMemoryStore

from assistant.agents.backend import INPUT_NEEDED
from assistant.agents.service import (
    AgentSessionService,
    permission_entity_id,
    session_entity_id,
)
from assistant.agents.t3_backend import T3Backend
from assistant.agents.t3_connection import (
    T3RpcError,
    T3TokenProvider,
    find_local_t3_server,
)
from assistant.agents.t3_mapper import _truncate, map_projection_to_entities
from assistant.model.agent_control import AgentSession, PermissionRequest
from assistant.model.trajectory import Message, Request, Run, ToolCall, ToolResult


def _validate_v2_command(cmd: dict[str, Any]) -> str | None:
    """Enforce the installed T3 Code v0.1.12 orchestration command schemas."""
    ctype = cmd.get("type")
    if not cmd.get("commandId"):
        return "missing commandId"
    if ctype == "message.dispatch":
        required = (
            "threadId",
            "messageId",
            "text",
            "attachments",
            "createdBy",
            "creationSource",
            "dispatchMode",
        )
        missing = [k for k in required if k not in cmd]
        if missing:
            return f"message.dispatch missing {missing}"
        if (
            not isinstance(cmd["dispatchMode"], dict)
            or "type" not in cmd["dispatchMode"]
        ):
            return "message.dispatch invalid dispatchMode"
        return None
    if ctype == "run.interrupt":
        if not cmd.get("threadId") or not cmd.get("runId"):
            return "run.interrupt requires threadId and runId"
        return None
    if ctype == "runtime-request.respond":
        if not cmd.get("threadId") or not cmd.get("requestId"):
            return "runtime-request.respond requires threadId and requestId"
        decision = cmd.get("decision")
        if decision not in (
            "accept",
            "acceptForSession",
            "acceptAlways",
            "decline",
            "cancel",
        ):
            return f"invalid decision: {decision}"
        if "note" in cmd:
            return "runtime-request.respond uses 'feedback', not 'note'"
        if "feedback" in cmd:
            if (
                decision != "decline"
                or not isinstance(cmd["feedback"], str)
                or not cmd["feedback"].strip()
            ):
                return "feedback is only valid for nonblank declines"
        return None
    if ctype == "thread.create":
        required = (
            "threadId",
            "projectId",
            "title",
            "modelSelection",
            "runtimeMode",
            "interactionMode",
            "branch",
            "worktreePath",
            "createdBy",
            "creationSource",
        )
        missing = [k for k in required if k not in cmd]
        if missing:
            return f"thread.create missing {missing}"
        return None
    return f"unsupported command type: {ctype}"


class _FakeT3Server:
    """Real local HTTP + WebSocket server speaking T3 Code Orchestration V2 Effect RPC."""

    def __init__(self, tmp_path: Path) -> None:
        self.t3_home = tmp_path / ".t3"
        (self.t3_home / "userdata").mkdir(parents=True)
        self.valid_token = "fresh-token"
        self.tickets: set[str] = set()
        self.commands: list[dict[str, Any]] = []
        self.acks: list[str] = []
        self.interrupts: list[str] = []
        self.ws_connections: list[WebSocket] = []
        self.shell_stream: tuple[WebSocket, str] | None = None
        self.thread_stream_ids: dict[str, tuple[WebSocket, str]] = {}
        self.fail_thread_ids: set[str] = set()
        self.hold_thread_ids: set[str] = set()
        self.port: int = 0
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        self.thread_projection: dict[str, Any] = {
            "thread": {
                "id": "th-1",
                "title": "Active thread",
                "interactionMode": "default",
                "status": "running",
            },
            "runs": [
                {
                    "id": "run-1",
                    "status": "running",
                    "providerInstanceId": "antigravity",
                    "modelSelection": {
                        "instanceId": "antigravity",
                        "model": "gemini-4-neon",
                    },
                    "requestedAt": "2026-11-28T10:00:00Z",
                    "startedAt": "2026-11-28T10:00:01Z",
                },
                {
                    "id": "run-0",
                    "status": "rolled_back",
                    "providerInstanceId": "antigravity",
                    "requestedAt": "2026-11-28T09:59:00Z",
                },
            ],
            "visibleTurnItems": [
                {
                    "position": 0,
                    "visibility": "inherited",
                    "sourceThreadId": "th-parent",
                    "sourceItemId": "item-inherited-1",
                    "item": {
                        "id": "item-inherited-1",
                        "runId": "run-0",
                        "type": "user_message",
                        "ordinal": 0,
                        "status": "completed",
                        "messageId": "m-inherited-1",
                        "text": "Inherited prompt from parent",
                        "attachments": [],
                        "startedAt": "2026-11-28T09:59:01Z",
                    },
                },
                {
                    "position": 1,
                    "visibility": "local",
                    "sourceThreadId": "th-1",
                    "sourceItemId": "item-user-1",
                    "item": {
                        "id": "item-user-1",
                        "runId": "run-1",
                        "type": "user_message",
                        "ordinal": 1,
                        "status": "completed",
                        "messageId": "m-user-1",
                        "text": "Run tests please",
                        "attachments": [],
                        "startedAt": "2026-11-28T10:00:01Z",
                    },
                },
                {
                    "position": 2,
                    "visibility": "local",
                    "sourceThreadId": "th-1",
                    "sourceItemId": "item-tool-1",
                    "item": {
                        "id": "item-tool-1",
                        "runId": "run-1",
                        "type": "command_execution",
                        "ordinal": 2,
                        "status": "completed",
                        "toolName": "run_command",
                        "input": "pytest -q",
                        "output": "X" * 300,
                        "exitCode": 0,
                        "startedAt": "2026-11-28T10:00:02Z",
                        "completedAt": "2026-11-28T10:00:03Z",
                    },
                },
                {
                    "position": 3,
                    "visibility": "local",
                    "sourceThreadId": "th-1",
                    "sourceItemId": "item-asst-1",
                    "item": {
                        "id": "item-asst-1",
                        "runId": "run-1",
                        "type": "assistant_message",
                        "ordinal": 3,
                        "status": "running",
                        "streaming": True,
                        "messageId": "m-asst-1",
                        "text": "Running ",
                        "startedAt": "2026-11-28T10:00:04Z",
                    },
                },
            ],
            "turnItems": [
                # Rolled-back raw item excluded from visibleTurnItems: must NOT be restored.
                {
                    "id": "item-rolled-back",
                    "runId": "run-0",
                    "type": "assistant_message",
                    "ordinal": 99,
                    "status": "completed",
                    "messageId": "m-rolled-back",
                    "text": "Rolled back answer that must stay hidden",
                    "startedAt": "2026-11-28T09:59:02Z",
                },
            ],
            "messages": [
                # Duplicate of item-user-1 (must be deduplicated by messageId)
                {
                    "id": "m-user-1",
                    "runId": "run-1",
                    "role": "user",
                    "text": "Run tests please",
                    "createdAt": "2026-11-28T10:00:01Z",
                },
                # Message of rolled-back hidden item (must NOT be resurrected!)
                {
                    "id": "m-rolled-back",
                    "runId": "run-0",
                    "role": "assistant",
                    "text": "Rolled back answer that must stay hidden",
                    "createdAt": "2026-11-28T09:59:02Z",
                },
                # Standalone message with no corresponding turnItem (must be kept!)
                {
                    "id": "m-standalone-1",
                    "runId": "run-1",
                    "role": "assistant",
                    "text": "Standalone system summary",
                    "createdAt": "2026-11-28T10:00:05Z",
                },
            ],
        }

        app = FastAPI()

        @app.post("/api/auth/websocket-ticket")
        async def mint_ticket(req: FastAPIRequest):
            auth = req.headers.get("authorization", "")
            proto = req.headers.get("x-t3-orchestration-protocol")
            if proto != "2":
                return JSONResponse({"error": "bad_protocol"}, status_code=426)
            if auth != f"Bearer {self.valid_token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            ticket = f"ticket-{len(self.tickets) + 1}"
            self.tickets.add(ticket)
            return {"ticket": ticket, "expiresAt": "2099-01-01T00:00:00Z"}

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket):
            proto = ws.query_params.get("orchestrationProtocol")
            ticket = ws.query_params.get("wsTicket")
            if proto != "2" or ticket not in self.tickets:
                await ws.close(code=4401)
                return
            self.tickets.discard(ticket)
            await ws.accept()
            self.ws_connections.append(ws)
            try:
                while True:
                    frame = await ws.receive_json()
                    tag = frame.get("_tag")
                    if tag == "Ack":
                        self.acks.append(str(frame.get("requestId")))
                        continue
                    if tag == "Interrupt":
                        self.interrupts.append(str(frame.get("requestId")))
                        continue
                    if tag != "Request":
                        continue
                    req_id = str(frame["id"])
                    rpc_tag = frame["tag"]
                    payload = frame.get("payload") or {}
                    if rpc_tag == "orchestration.subscribeShell":
                        self.shell_stream = (ws, req_id)
                        await ws.send_json(
                            {
                                "_tag": "Chunk",
                                "requestId": req_id,
                                "values": [
                                    {
                                        "kind": "snapshot",
                                        "snapshot": {
                                            "schemaVersion": 2,
                                            "snapshotSequence": 1,
                                            "projects": [
                                                {
                                                    "id": "proj-1",
                                                    "title": "misli",
                                                    "workspaceRoot": "/sync/projects/misli",
                                                    "defaultModelSelection": {
                                                        "instanceId": "antigravity",
                                                        "model": "gemini-4-neon",
                                                    },
                                                }
                                            ],
                                            "threads": [
                                                {
                                                    "id": "th-1",
                                                    "projectId": "proj-1",
                                                    "title": "Active thread",
                                                    "providerInstanceId": "antigravity",
                                                    "activeRunId": "run-1",
                                                    "latestRunId": "run-1",
                                                    "status": "running",
                                                    "updatedAt": "2026-11-28T10:00:05Z",
                                                    "archivedAt": None,
                                                    "deletedAt": None,
                                                    "pendingRuntimeRequest": {
                                                        "id": "perm-1",
                                                        "title": "Allow pytest",
                                                        "status": "pending",
                                                        "createdAt": "2026-11-28T10:00:05Z",
                                                    },
                                                    # Real T3 v0.1.12 shell snapshots emit null here.
                                                    "latestVisibleMessage": None,
                                                },
                                                {
                                                    "id": "th-archived",
                                                    "projectId": "proj-1",
                                                    "title": "Archived thread",
                                                    "status": "completed",
                                                    "archivedAt": "2026-11-27T00:00:00Z",
                                                    "deletedAt": None,
                                                },
                                                {
                                                    "id": "th-filtered",
                                                    "projectId": "proj-other",
                                                    "title": "Filtered out",
                                                    "status": "idle",
                                                    "archivedAt": None,
                                                    "deletedAt": None,
                                                },
                                            ],
                                            "archivedThreads": [],
                                        },
                                    },
                                    # Follow-up project-only patch sent by real T3 v0.1.12.
                                    {
                                        "kind": "snapshot",
                                        "resolvedRepositoryIdentityRoots": [
                                            "/sync/projects/misli"
                                        ],
                                        "snapshot": {
                                            "schemaVersion": 2,
                                            "snapshotSequence": 1,
                                            "projects": [
                                                {
                                                    "id": "proj-1",
                                                    "title": "misli",
                                                    "workspaceRoot": "/sync/projects/misli",
                                                    "defaultModelSelection": {
                                                        "instanceId": "antigravity",
                                                        "model": "gemini-4-neon",
                                                    },
                                                }
                                            ],
                                            "threads": [],
                                            "archivedThreads": [],
                                        },
                                    },
                                ],
                            }
                        )
                    elif rpc_tag == "orchestration.subscribeThread":
                        tid = str(payload["threadId"])
                        self.thread_stream_ids[tid] = (ws, req_id)
                        if tid in self.fail_thread_ids:
                            await ws.send_json(
                                {
                                    "_tag": "Exit",
                                    "requestId": req_id,
                                    "exit": {
                                        "_tag": "Failure",
                                        "cause": {"error": "thread_not_found"},
                                    },
                                }
                            )
                            continue
                        if tid in self.hold_thread_ids:
                            continue
                        await ws.send_json(
                            {
                                "_tag": "Chunk",
                                "requestId": req_id,
                                "values": [
                                    {
                                        "kind": "snapshot",
                                        "snapshotSequence": 10,
                                        "projection": json.loads(
                                            json.dumps(self.thread_projection)
                                        ),
                                    }
                                ],
                            }
                        )
                    elif rpc_tag == "server.getConfig":
                        await ws.send_json(
                            {
                                "_tag": "Exit",
                                "requestId": req_id,
                                "exit": {
                                    "_tag": "Success",
                                    "value": {
                                        "providers": [
                                            {
                                                "instanceId": "codex",
                                                "driver": "codex",
                                                "displayName": "Codex",
                                                "enabled": True,
                                                "status": "ready",
                                                "models": [
                                                    {
                                                        "slug": "gpt-6.2-sol",
                                                        "name": "GPT-6.2-Sol",
                                                        "capabilities": {
                                                            "optionDescriptors": [
                                                                {
                                                                    "id": "reasoningEffort",
                                                                    "label": "Reasoning",
                                                                    "type": "select",
                                                                    "currentValue": "low",
                                                                    "options": [
                                                                        {
                                                                            "id": "low",
                                                                            "label": "Low",
                                                                            "isDefault": True,
                                                                        },
                                                                        {
                                                                            "id": "high",
                                                                            "label": "High",
                                                                        },
                                                                    ],
                                                                }
                                                            ]
                                                        },
                                                    }
                                                ],
                                            },
                                            {
                                                "instanceId": "cursor",
                                                "driver": "cursor",
                                                "displayName": "Cursor",
                                                "enabled": False,
                                                "status": "disabled",
                                                "models": [{"slug": "x", "name": "X"}],
                                            },
                                        ]
                                    },
                                },
                            }
                        )
                    elif rpc_tag == "orchestration.dispatchCommand":
                        err = _validate_v2_command(payload)
                        if err is not None:
                            await ws.send_json(
                                {
                                    "_tag": "Exit",
                                    "requestId": req_id,
                                    "exit": {"_tag": "Failure", "cause": err},
                                }
                            )
                        else:
                            self.commands.append(payload)
                            await ws.send_json(
                                {
                                    "_tag": "Exit",
                                    "requestId": req_id,
                                    "exit": {"_tag": "Success", "value": {"ok": True}},
                                }
                            )
            except (WebSocketDisconnect, RuntimeError):
                pass

        self._app = app

    def start(self) -> None:
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]

        runtime_file = self.t3_home / "userdata" / "server-runtime.json"
        runtime_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "pid": os.getpid(),
                    "host": "127.0.0.1",
                    "port": self.port,
                    "origin": f"http://127.0.0.1:{self.port}",
                    "serverVersion": "0.1.12",
                }
            ),
            encoding="utf-8",
        )

        config = uvicorn.Config(
            self._app, host="127.0.0.1", port=self.port, log_level="warning"
        )
        self._server = uvicorn.Server(config)

        def _run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_until_complete(self._server.serve())

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        for _ in range(100):
            if self._server.started:
                break
            threading.Event().wait(0.02)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def push_shell_event(self, value: dict[str, Any]) -> None:
        assert self._loop is not None and self.shell_stream is not None
        ws, req_id = self.shell_stream
        fut = asyncio.run_coroutine_threadsafe(
            ws.send_json({"_tag": "Chunk", "requestId": req_id, "values": [value]}),
            self._loop,
        )
        fut.result(timeout=3.0)

    def push_thread_event(self, thread_id: str, value: dict[str, Any]) -> None:
        assert self._loop is not None
        ws, req_id = self.thread_stream_ids[thread_id]
        fut = asyncio.run_coroutine_threadsafe(
            ws.send_json({"_tag": "Chunk", "requestId": req_id, "values": [value]}),
            self._loop,
        )
        fut.result(timeout=3.0)

    def push_defect(self, defect: str) -> None:
        assert self._loop is not None and self.shell_stream is not None
        ws, _ = self.shell_stream
        asyncio.run_coroutine_threadsafe(
            ws.send_json({"_tag": "Defect", "defect": defect}),
            self._loop,
        )

    def drop_all_ws(self) -> None:
        assert self._loop is not None

        async def _close_all():
            for ws in list(self.ws_connections):
                try:
                    await ws.close(code=1012)
                except Exception:
                    pass

        asyncio.run_coroutine_threadsafe(_close_all(), self._loop)


class _RefreshingTokenProvider(T3TokenProvider):
    """Returns a stale token first, then refreshes to the valid token on 401."""

    def __init__(self, fresh_token: str) -> None:
        super().__init__()
        self._fresh = fresh_token
        self.refresh_calls = 0

    @property
    def can_refresh(self) -> bool:
        return True

    def get_token(self, origin: str, *, force_refresh: bool = False) -> str:
        if force_refresh:
            self.refresh_calls += 1
            return self._fresh
        return "expired-token"


async def _wait_for(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("Timed out waiting for condition")


def test_t3_backend_end_to_end_workflow(tmp_path: Path):
    asyncio.run(_run_t3_workflow(tmp_path))


async def _run_t3_workflow(tmp_path: Path):
    server = _FakeT3Server(tmp_path)
    server.start()
    tokens = _RefreshingTokenProvider(server.valid_token)
    service = AgentSessionService()
    backend = T3Backend(
        events=service.events_for("t3"),
        t3_home=server.t3_home,
        token_provider=tokens,
        session_filter=lambda t: t.get("projectId") == "proj-1",
        retry_delay=0.05,
    )
    service.add_backend(backend, default=True)
    service.start()
    sid = session_entity_id("t3", "th-1")

    try:
        # 1. Discovery finds local server, refreshes 401 token, lists active & filtered threads.
        ep = find_local_t3_server(server.t3_home)
        assert ep is not None and ep.origin == f"http://127.0.0.1:{server.port}"
        await _wait_for(lambda: service.store.find_one(id=sid) is not None)
        assert tokens.refresh_calls == 1
        session = service.store.find_one(id=sid)
        assert isinstance(session, AgentSession)
        assert session.status == INPUT_NEEDED
        assert session.working_directory == "/sync/projects/misli"
        assert session.last_message == ""
        assert session.has_history is True
        assert service.store.find_one(id=session_entity_id("t3", "th-archived")) is None
        assert service.store.find_one(id=session_entity_id("t3", "th-filtered")) is None

        # Cumulative shell preview (when populated) appends suffix rather than concatenating
        # and ignores user previews.
        server.push_shell_event(
            {
                "kind": "thread.updated",
                "sequence": 2,
                "location": "active",
                "thread": {
                    "id": "th-1",
                    "projectId": "proj-1",
                    "title": "Active thread",
                    "providerInstanceId": "antigravity",
                    "activeRunId": "run-1",
                    "latestRunId": "run-1",
                    "status": "running",
                    "updatedAt": "2026-11-28T10:00:06Z",
                    "archivedAt": None,
                    "deletedAt": None,
                    "pendingRuntimeRequest": {
                        "id": "perm-1",
                        "title": "Allow pytest",
                        "status": "pending",
                        "createdAt": "2026-11-28T10:00:05Z",
                    },
                    "latestVisibleMessage": {
                        "id": "m-asst-1",
                        "role": "assistant",
                        "text": "Hello",
                    },
                },
            }
        )
        await _wait_for(
            lambda: isinstance(s := service.store.find_one(id=sid), AgentSession)
            and s.last_message == "Hello"
        )
        server.push_shell_event(
            {
                "kind": "thread.updated",
                "sequence": 3,
                "location": "active",
                "thread": {
                    "id": "th-1",
                    "projectId": "proj-1",
                    "title": "Active thread",
                    "providerInstanceId": "antigravity",
                    "activeRunId": "run-1",
                    "latestRunId": "run-1",
                    "status": "running",
                    "updatedAt": "2026-11-28T10:00:06Z",
                    "archivedAt": None,
                    "deletedAt": None,
                    "pendingRuntimeRequest": {
                        "id": "perm-1",
                        "title": "Allow pytest",
                        "status": "pending",
                        "createdAt": "2026-11-28T10:00:05Z",
                    },
                    "latestVisibleMessage": {
                        "id": "m-asst-1",
                        "role": "assistant",
                        "text": "Hello world",
                    },
                },
            }
        )
        await _wait_for(
            lambda: isinstance(s := service.store.find_one(id=sid), AgentSession)
            and s.last_message == "Hello world"
        )
        server.push_shell_event(
            {
                "kind": "thread.updated",
                "sequence": 3,
                "location": "active",
                "thread": {
                    "id": "th-1",
                    "projectId": "proj-1",
                    "title": "Active thread",
                    "providerInstanceId": "antigravity",
                    "activeRunId": "run-1",
                    "latestRunId": "run-1",
                    "status": "running",
                    "updatedAt": "2026-11-28T10:00:07Z",
                    "archivedAt": None,
                    "deletedAt": None,
                    "pendingRuntimeRequest": {
                        "id": "perm-1",
                        "title": "Allow pytest",
                        "status": "pending",
                        "createdAt": "2026-11-28T10:00:05Z",
                    },
                    "latestVisibleMessage": {
                        "id": "m-user-9",
                        "role": "user",
                        "text": "User text must not overwrite assistant preview",
                    },
                },
            }
        )
        await asyncio.sleep(0.05)
        assert service.store.find_one(id=sid).last_message == "Hello world"

        # Project updates refresh affected session working directories.
        server.push_shell_event(
            {
                "kind": "project.updated",
                "sequence": 4,
                "project": {
                    "id": "proj-1",
                    "title": "misli",
                    "workspaceRoot": "/sync/projects/misli-renamed",
                    "defaultModelSelection": {
                        "instanceId": "antigravity",
                        "model": "gemini-4-neon",
                    },
                },
            }
        )
        await _wait_for(
            lambda: isinstance(s := service.store.find_one(id=sid), AgentSession)
            and s.working_directory == "/sync/projects/misli-renamed"
        )
        # Restore project root for create_session below.
        server.push_shell_event(
            {
                "kind": "project.updated",
                "sequence": 5,
                "project": {
                    "id": "proj-1",
                    "title": "misli",
                    "workspaceRoot": "/sync/projects/misli",
                    "defaultModelSelection": {
                        "instanceId": "antigravity",
                        "model": "gemini-4-neon",
                    },
                },
            }
        )
        await _wait_for(
            lambda: isinstance(s := service.store.find_one(id=sid), AgentSession)
            and s.working_directory == "/sync/projects/misli"
        )

        # Pending permission from shell snapshot is exposed in roster store.
        pid = permission_entity_id(sid, "perm-1")
        await _wait_for(lambda: service.store.find_one(id=pid) is not None)
        perm = service.store.find_one(id=pid)
        assert (
            isinstance(perm, PermissionRequest)
            and perm.action_summary == "Allow pytest"
        )

        # 2. V2 commands validate strictly on server side (accept omits feedback; decline sends it).
        rpc_res = await service.handle_rpc(
            {
                "id": "rpc-1",
                "method": "resolve_permission",
                "params": {"permission_id": pid, "decision": "approve", "note": "ok"},
            }
        )
        assert "result" in rpc_res
        assert service.store.find_one(id=pid) is None
        assert server.commands[-1]["type"] == "runtime-request.respond"
        assert server.commands[-1]["decision"] == "accept"
        assert "feedback" not in server.commands[-1]

        # Declining a permission with a note sends `feedback`.
        await backend.resolve_permission(
            "th-1", "perm-2", approved=False, note="Not now"
        )
        assert server.commands[-1]["type"] == "runtime-request.respond"
        assert server.commands[-1]["decision"] == "decline"
        assert server.commands[-1]["feedback"] == "Not now"

        rpc_res = await service.handle_rpc(
            {
                "id": "rpc-2",
                "method": "send_prompt",
                "params": {"session_id": sid, "text": "Keep going"},
            }
        )
        assert "result" in rpc_res
        assert server.commands[-1]["type"] == "message.dispatch"
        assert server.commands[-1]["text"] == "Keep going"
        assert server.commands[-1]["dispatchMode"] == {"type": "queue_after_active"}

        rpc_res = await service.handle_rpc(
            {"id": "rpc-3", "method": "cancel_turn", "params": {"session_id": sid}}
        )
        assert "result" in rpc_res
        assert server.commands[-1]["type"] == "run.interrupt"
        assert server.commands[-1]["runId"] == "run-1"

        created_sid = await service.create_session(
            Path("/sync/projects/misli/vii-assistant")
        )
        assert created_sid.startswith("t3:")
        assert server.commands[-1]["type"] == "thread.create"
        assert server.commands[-1]["projectId"] == "proj-1"
        assert server.commands[-1]["modelSelection"]["model"] == "gemini-4-neon"

        # AgentSettings entity carries extracted T3 catalog (enabled providers only + projects),
        # and create_session RPC forwards explicit harness/model/effort and remembers defaults.
        from assistant.model.agent_control import AGENT_SETTINGS_ID, AgentSettings

        settings_ent = service.store.find_one(id=AGENT_SETTINGS_ID)
        assert isinstance(settings_ent, AgentSettings)
        catalog = json.loads(settings_ent.catalog_json)
        t3_cat = catalog["backends"][0]
        assert [p["id"] for p in t3_cat["providers"]] == ["codex"]
        assert t3_cat["providers"][0]["models"][0]["effort"]["id"] == "reasoningEffort"
        assert t3_cat["projects"][0]["workspaceRoot"] == "/sync/projects/misli"

        rpc_create = await service.handle_rpc(
            {
                "id": "rpc-create",
                "method": "create_session",
                "params": {
                    "working_directory": "/sync/projects/misli",
                    "backend": "t3",
                    "provider": "codex",
                    "model": "gpt-6.2-sol",
                    "effort_option_id": "reasoningEffort",
                    "effort": "high",
                },
            }
        )
        assert "result" in rpc_create
        assert server.commands[-1]["type"] == "thread.create"
        assert server.commands[-1]["modelSelection"] == {
            "instanceId": "codex",
            "model": "gpt-6.2-sol",
            "options": [{"id": "reasoningEffort", "value": "high"}],
        }
        updated_settings = service.store.find_one(id=AGENT_SETTINGS_ID)
        assert isinstance(updated_settings, AgentSettings)
        assert updated_settings.default_provider == "codex"
        assert updated_settings.default_model == "gpt-6.2-sol"
        assert updated_settings.default_effort_option_id == "reasoningEffort"
        assert updated_settings.default_effort == "high"
        assert updated_settings.default_workspace == "/sync/projects/misli"

        with pytest.raises(ValueError, match="No T3 project matches"):
            await service.create_session(Path("/unrelated/directory"))

        # 3. Atomic open_session_store + AgentSessionService.open_session_endpoint hydration,
        #    valid JSON ToolCall.arguments, exact truncation, live V2 events, reconnect delete,
        #    fail-fast stream Exit, and cancellation cleanup.
        async with service.open_session_endpoint(
            sid, max_tool_result_chars=80
        ) as endpoint:
            traj_store = endpoint._store
            assert isinstance(traj_store.find_one(id="req:run-1"), Request)
            assert isinstance(traj_store.find_one(id="run-1"), Run)
            assert traj_store.find_one(id="run-0").status == "cancelled"
            # Inherited visible item + deduplicated messages + standalone message;
            # rolled-back raw turnItem and its message stay hidden!
            assert isinstance(traj_store.find_one(id="item-inherited-1"), Message)
            assert traj_store.find_one(id="m-user-1") is None
            assert traj_store.find_one(id="item-rolled-back") is None
            assert traj_store.find_one(id="m-rolled-back") is None
            assert isinstance(traj_store.find_one(id="m-standalone-1"), Message)

            tc = traj_store.find_one(id="tc:item-tool-1")
            tr = traj_store.find_one(id="tr:item-tool-1")
            assert isinstance(tc, ToolCall) and tc.name == "run_command"
            assert json.loads(tc.arguments) == {"command": "pytest -q"}
            assert (
                isinstance(tr, ToolResult)
                and len(tr.text) <= 80
                and "truncated" in tr.text
            )

            # Consecutive V2 turn-item.updated events stream live updates.
            server.push_thread_event(
                "th-1",
                {
                    "kind": "event",
                    "sequence": 11,
                    "event": {
                        "type": "turn-item.updated",
                        "payload": {
                            "id": "item-asst-1",
                            "runId": "run-1",
                            "type": "assistant_message",
                            "ordinal": 3,
                            "status": "running",
                            "streaming": True,
                            "messageId": "m-asst-1",
                            "text": "Running pytest...",
                        },
                    },
                },
            )
            await _wait_for(
                lambda: isinstance(m := traj_store.find_one(id="item-asst-1"), Message)
                and m.text == "Running pytest..."
            )
            server.push_thread_event(
                "th-1",
                {
                    "kind": "event",
                    "sequence": 12,
                    "event": {
                        "type": "turn-item.updated",
                        "payload": {
                            "id": "item-asst-1",
                            "runId": "run-1",
                            "type": "assistant_message",
                            "ordinal": 3,
                            "status": "completed",
                            "streaming": False,
                            "messageId": "m-asst-1",
                            "text": "Running pytest... Done.",
                        },
                    },
                },
            )
            await _wait_for(
                lambda: isinstance(m := traj_store.find_one(id="item-asst-1"), Message)
                and m.text == "Running pytest... Done."
                and m.status == "complete"
            )

            # Connection-level Defect tears down socket and triggers reconnect + rehydration
            # (updating items AND reconciling removed items, and refreshing roster preview!).
            server.thread_projection["visibleTurnItems"][3]["item"][
                "text"
            ] = "Recovered after defect"
            server.thread_projection["messages"] = [
                m
                for m in server.thread_projection["messages"]
                if m["id"] != "m-standalone-1"
            ]
            server.push_defect("simulated_defect")
            await _wait_for(
                lambda: isinstance(m := traj_store.find_one(id="item-asst-1"), Message)
                and m.text == "Recovered after defect"
                and traj_store.find_one(id="m-standalone-1") is None,
                timeout=5.0,
            )
            assert (
                service.store.find_one(id=sid).last_message == "Recovered after defect"
            )
            _, thread_req_id = server.thread_stream_ids["th-1"]

        # Exiting open_session_endpoint interrupts the specific thread stream & leaves 0 watches.
        await _wait_for(lambda: thread_req_id in server.interrupts)
        assert server.shell_stream is not None and server.shell_stream[1] in server.acks
        assert service.open_session_store_count == 0
        assert len(backend._watches) == 0

        # 4. Stream Exit error surfaces immediately (no 15s hang), and CancelledError leaks 0 watches.
        server.fail_thread_ids.add("th-missing")
        with pytest.raises(T3RpcError, match="thread_not_found"):
            await backend.open_session_store("th-missing", InMemoryStore())
        assert len(backend._watches) == 0

        server.hold_thread_ids.add("th-slow")
        pending_open = asyncio.create_task(
            backend.open_session_store("th-slow", InMemoryStore())
        )
        await _wait_for(lambda: "th-slow" in server.thread_stream_ids)
        _, slow_req_id = server.thread_stream_ids["th-slow"]
        pending_open.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending_open
        await _wait_for(lambda: slow_req_id in server.interrupts)
        assert len(backend._watches) == 0

        # 5. Truncation edge cases honor small & zero caps exactly.
        assert _truncate("abcdef", 0) == ""
        assert _truncate("abcdef", 1) == "…"
        assert len(_truncate("abcdef" * 10, 10)) <= 10
        assert len(_truncate("abcdef" * 10, 40)) <= 40

        # Starting run without startedAt maps to pending.
        ents = map_projection_to_entities(
            {
                "runs": [
                    {
                        "id": "r-start",
                        "status": "starting",
                        "requestedAt": "2026-11-28T10:00:00Z",
                    }
                ]
            }
        )
        assert any(
            isinstance(e, Run) and e.id == "r-start" and e.status == "pending"
            for e in ents
        )
    finally:
        await service.stop()
        server.stop()


def test_t3_token_issue_uses_create_no_window_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issuing a T3 bearer token on Windows must not flash a console window."""
    import assistant.agents.t3_connection as t3_conn

    captured: list[dict[str, Any]] = []

    def fake_check_output(cmd: list[str], **kwargs: Any) -> str:
        captured.append({"cmd": cmd, "kwargs": kwargs})
        return json.dumps({"token": "tok-win", "sessionId": "sid-1"})

    monkeypatch.setattr(t3_conn.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(
        t3_conn.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False
    )
    monkeypatch.setattr(t3_conn.sys, "platform", "win32")

    provider = T3TokenProvider(
        cache_path=tmp_path / "t3-session.json",
        t3_cli=r"C:\Users\me\.t3\bin\t3.cmd",
    )
    assert provider.get_token("http://127.0.0.1:3773", force_refresh=True) == "tok-win"
    assert len(captured) == 1
    assert captured[0]["kwargs"].get("creationflags") == 0x08000000
    assert captured[0]["kwargs"].get("stdin") == t3_conn.subprocess.DEVNULL

    monkeypatch.setattr(t3_conn.sys, "platform", "linux")
    assert provider.get_token("http://127.0.0.1:3773", force_refresh=True) == "tok-win"
    assert len(captured) == 2
    assert "creationflags" not in captured[1]["kwargs"]


def test_t3_windows_project_matching_and_scratch_sort() -> None:
    """Windows backslash/case paths match project roots and sort scratch last."""
    emitted: list[dict[str, Any]] = []

    class _Events:
        def catalog_updated(self, catalog: dict[str, Any]) -> None:
            emitted.append(catalog)

    backend = T3Backend(events=_Events())  # type: ignore[arg-type]
    backend._projects = {
        "p-root": {
            "id": "p-root",
            "title": "Root",
            "workspaceRoot": r"C:\Users\Me\Code",
        },
        "p-sub": {
            "id": "p-sub",
            "title": "Misli",
            "workspaceRoot": r"C:\Users\Me\Code\misli\\",
        },
        "p-scratch": {
            "id": "p-scratch",
            "title": "Alpha Scratch",
            "workspaceRoot": r"C:\Users\Me\.t3\userdata\Scratch\tmp",
        },
    }

    assert backend._match_project_id(r"c:\users\me\code\misli\vii-assistant") == "p-sub"
    assert backend._match_project_id("C:/Users/Me/Code/misli") == "p-sub"
    assert backend._match_project_id(r"C:\Users\Me\Code\other") == "p-root"
    assert backend._match_project_id(r"C:\Users\Me\Code2\repo") is None

    backend._emit_catalog()
    assert len(emitted) == 1
    assert [p["id"] for p in emitted[0]["projects"]] == [
        "p-sub",
        "p-root",
        "p-scratch",
    ]


def test_t3_find_local_server_explicit_url_and_wsl_unc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VII_T3_SERVER_URL overrides local discovery and WSL UNC paths skip Win32 PID checks."""
    import assistant.agents.t3_connection as t3_conn

    monkeypatch.setenv("VII_T3_SERVER_URL", "http://127.0.0.1:3773/")
    ep = find_local_t3_server()
    assert ep is not None
    assert ep.origin == "http://127.0.0.1:3773"
    assert ep.ws_origin == "ws://127.0.0.1:3773"
    assert ep.pid == 0

    assert t3_conn._is_wsl_unc_path(Path(r"\\wsl$\Ubuntu\home\p10\.t3")) is True
    assert (
        t3_conn._is_wsl_unc_path(Path(r"\\wsl.localhost\Ubuntu\home\p10\.t3")) is True
    )
    assert t3_conn._is_wsl_unc_path(Path(r"C:\Users\p10\.t3")) is False
    assert t3_conn._is_wsl_unc_path(Path("/home/p10/.t3")) is False

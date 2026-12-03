"""Workflow tests for the agent control plane (Phase A2: per-session stores & thin RPC)."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import attrs
import pytest
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from sivkit.storage.change import Change
from sivkit.storage.delta import Delta
from sivkit.storage.origin import Origin
from sivkit.storage.starlette_sync import StarletteSyncEndpoint
from starlette.testclient import TestClient

from assistant.agents.ahp_backend import AhpBackend
from assistant.agents.backend import BackendCapabilities, SessionInfo
from assistant.agents.service import (
    AgentSessionService,
    permission_entity_id,
    session_entity_id,
)
from assistant.model.agent_control import AgentSession, PermissionRequest
from assistant.model.trajectory import Message, Run, ToolCall, ToolResult


class _FakeAhpHost:
    """Minimal AHP Unix-socket server for end-to-end backend + service tests."""

    def __init__(self, tmp_path: Path) -> None:
        self.socket_path = tmp_path / "ahp.sock"
        self.entries_dir = tmp_path / "entries"
        self.entries_dir.mkdir()
        self.token = "test-ahp-token"
        self.dispatched: list[tuple[str, dict]] = []
        self._server = None
        self._ws = None

    async def start(self) -> None:
        self._server = await websockets.unix_serve(self._handler, str(self.socket_path))
        (self.entries_dir / "host.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 2,
                    "pid": os.getpid(),
                    "connectionToken": self.token,
                    "protocolVersion": "1.1.0",
                    "endpoint": {"type": "socket", "path": str(self.socket_path)},
                }
            )
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def notify(self, method: str, params: dict) -> None:
        assert self._ws is not None
        await self._ws.send(
            json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        )

    async def _handler(self, ws) -> None:
        self._ws = ws
        async for raw in ws:
            msg = json.loads(raw)
            method = msg.get("method")
            req_id = msg.get("id")
            if method == "initialize":
                await ws.send(
                    json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}})
                )
            elif method == "listSessions":
                await ws.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "items": [
                                    {
                                        "resource": "ahp-session:/s1",
                                        "title": "Fix sync",
                                        "status": 1,
                                        "provider": "copilotcli",
                                        "workingDirectories": ["file:///repo/vii"],
                                        "modifiedAt": "2026-11-24T10:00:00Z",
                                        "defaultChat": "ahp-chat:/c1",
                                    },
                                    {
                                        "resource": "ahp-session:/archived",
                                        "title": "Old",
                                        "status": 64,
                                        "workingDirectories": ["file:///repo/vii"],
                                    },
                                ]
                            },
                        }
                    )
                )
            elif method == "subscribe":
                await ws.send(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "snapshot": {"state": {"defaultChat": "ahp-chat:/c1"}}
                            },
                        }
                    )
                )
            elif method == "dispatchAction":
                params = msg["params"]
                self.dispatched.append((params["channel"], params["action"]))


async def _wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail("Timed out waiting for condition")
        await asyncio.sleep(0.01)


def test_ahp_backend_and_session_service_workflow(tmp_path: Path):
    asyncio.run(_run_ahp_workflow(tmp_path))


async def _run_ahp_workflow(tmp_path: Path):
    host = _FakeAhpHost(tmp_path)
    await host.start()
    service = AgentSessionService()
    backend = AhpBackend(events=service, entries_dir=host.entries_dir, retry_delay=0.05)
    service.set_backend(backend)
    service.start()
    sid = session_entity_id("ahp", "ahp-session:/s1")

    try:
        # 1. Initial listing populates active session and skips archived ones.
        await _wait_for(lambda: service.store.find_one(id=sid) is not None)
        session = service.store.find_one(id=sid)
        assert isinstance(session, AgentSession)
        assert session.title == "Fix sync"
        assert session.working_directory == "/repo/vii"
        assert (
            service.store.find_one(id=session_entity_id("ahp", "ahp-session:/archived"))
            is None
        )

        # 2. RPC send_prompt dispatches chat/turnStarted and streams reply into last_message.
        resp = await service.handle_rpc(
            {
                "id": "r1",
                "method": "send_prompt",
                "params": {"session_id": sid, "text": "Run tests"},
            }
        )
        assert "result" in resp and resp["id"] == "r1"
        await _wait_for(lambda: len(host.dispatched) == 1)
        channel, action = host.dispatched[0]
        assert channel == "ahp-chat:/c1"
        assert action["type"] == "chat/turnStarted"
        assert action["message"]["text"] == "Run tests"
        turn_id = action["turnId"]
        assert resp["result"]["turn_id"] == turn_id

        await host.notify(
            "action",
            {
                "channel": "ahp-chat:/c1",
                "action": {
                    "type": "chat/responsePart",
                    "turnId": turn_id,
                    "part": {"id": "p1", "kind": "markdown", "content": "Running "},
                },
            },
        )
        await host.notify(
            "action",
            {
                "channel": "ahp-chat:/c1",
                "action": {
                    "type": "chat/delta",
                    "turnId": turn_id,
                    "partId": "p1",
                    "content": "pytest now.",
                },
            },
        )
        await _wait_for(
            lambda: isinstance(s := service.store.find_one(id=sid), AgentSession)
            and s.last_message == "Running pytest now."
        )

        # 3. Tool-call confirmation creates PermissionRequest; RPC resolve_permission resolves & clears it.
        await host.notify(
            "action",
            {
                "channel": "ahp-chat:/c1",
                "action": {
                    "type": "chat/toolCallConfirmation",
                    "requestId": "req-42",
                    "title": "Run git status",
                },
            },
        )
        pid = permission_entity_id(sid, "req-42")
        await _wait_for(lambda: service.store.find_one(id=pid) is not None)
        perm = service.store.find_one(id=pid)
        assert isinstance(perm, PermissionRequest)
        assert perm.action_summary == "Run git status"

        perm_resp = await service.handle_rpc(
            {
                "id": "r2",
                "method": "resolve_permission",
                "params": {
                    "permission_id": pid,
                    "decision": "approve",
                    "note": "go ahead",
                },
            }
        )
        assert perm_resp == {"id": "r2", "result": {"ok": True}}
        await _wait_for(
            lambda: len(host.dispatched) == 2 and service.store.find_one(id=pid) is None
        )
        assert host.dispatched[1][1] == {
            "type": "chat/toolCallConfirmationResponse",
            "requestId": "req-42",
            "approved": True,
            "reason": "go ahead",
        }

        # 4. RPC cancel_turn dispatches chat/turnCancelled; bad session/method return typed errors.
        cancel_resp = await service.handle_rpc(
            {"id": "r3", "method": "cancel_turn", "params": {"session_id": sid}}
        )
        assert cancel_resp == {"id": "r3", "result": {"ok": True}}
        await _wait_for(lambda: len(host.dispatched) == 3)
        assert host.dispatched[2][1]["type"] == "chat/turnCancelled"
        assert host.dispatched[2][1]["turnId"] == turn_id

        err_resp = await service.handle_rpc(
            {"id": "r4", "method": "cancel_turn", "params": {"session_id": "missing:1"}}
        )
        assert err_resp["error"]["code"] == "not_found"
    finally:
        await service.stop()
        await host.stop()


class _HistoryBackend:
    """Minimal history-capable backend exercising open_session_store refcounting & phone caps."""

    name = "t3"
    capabilities = BackendCapabilities(
        can_prompt=True, can_cancel=True, can_approve=True, has_history=True
    )

    def __init__(self) -> None:
        self.opens: list[tuple[str, int | None]] = []
        self.unsubscribes: list[tuple[str, int | None]] = []

    async def run(self) -> None:
        await asyncio.Future()

    async def create_session(
        self, working_directory: Path, *, model_selection: dict | None = None
    ) -> str:
        _ = model_selection
        return f"created:{working_directory}"

    async def send_prompt(self, external_id: str, text: str) -> str:
        return f"turn:{external_id}:{text}"

    async def cancel_turn(self, external_id: str, turn_id: str | None = None) -> None:
        return None

    async def resolve_permission(
        self, external_id: str, request_id: str, approved: bool, note: str = ""
    ) -> None:
        return None

    async def open_session_store(
        self, external_id: str, store, *, max_tool_result_chars: int | None = None
    ):
        self.opens.append((external_id, max_tool_result_chars))
        store.insert_one(Run(id="run-1", agent="codex", status="done"))
        store.insert_one(
            Message(id="m-1", run_id="run-1", seq=1, role="user", text="Check diff")
        )
        store.insert_one(
            ToolCall(
                id="tc-1",
                run_id="run-1",
                seq=2,
                call_id="c1",
                name="git_diff",
                arguments='{"path":"."}',
                status="complete",
            )
        )
        raw_out = "x" * 200
        out = (
            raw_out[:max_tool_result_chars]
            if max_tool_result_chars is not None
            else raw_out
        )
        store.insert_one(
            ToolResult(id="tr-1", run_id="run-1", seq=3, call_id="c1", text=out)
        )
        closed = False

        async def _unsub() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            self.unsubscribes.append((external_id, max_tool_result_chars))

        return _unsub

    def open_url(self, external_id: str) -> str:
        return f"t3://thread/{external_id}"


def test_per_session_store_refcount_truncation_and_rpc_ws(monkeypatch):
    from assistant.server import routes as routes_mod

    state: dict[str, object] = {}
    sid = session_entity_id("t3", "th-1")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service = AgentSessionService(phone_max_tool_result_chars=32)
        backend = _HistoryBackend()
        service.set_backend(backend)
        service.sessions_listed(
            [
                SessionInfo(
                    external_id="th-1",
                    title="Refactor",
                    status="idle",
                    provider="codex",
                    working_directory="/repo",
                    modified_at="2026-11-28T10:00:00Z",
                )
            ]
        )
        state["service"] = service
        state["backend"] = backend
        monkeypatch.setattr(routes_mod, "PAGE_TOKEN", "secret")
        monkeypatch.setattr(routes_mod.vii, "_agent_sessions", service)
        monkeypatch.setattr(
            routes_mod.vii,
            "_agent_sync_endpoint",
            StarletteSyncEndpoint(service.store, role="authority"),
        )
        yield
        await service.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(routes_mod.router)

    with TestClient(app) as client:
        service = state["service"]
        backend = state["backend"]
        assert isinstance(service, AgentSessionService)
        assert isinstance(backend, _HistoryBackend)
        # 1. Phone client receives truncated ToolResult.text; desktop client gets full raw text.
        with client.websocket_connect(
            f"/ws/chat-sync/{sid}?client=phone", subprotocols=["vii-token", "secret"]
        ) as phone_ws:
            phone_snap = phone_ws.receive_json()
            assert phone_snap["type"] == "full_state"
            phone_tr = next(
                e for e in phone_snap["entities"] if e["type_name"] == "ToolResult"
            )
            assert len(phone_tr["text"]) == 32

            # Concurrent desktop client opens a separate un-truncated store (two stores total).
            with client.websocket_connect(
                f"/ws/chat-sync/{sid}?client=desktop",
                subprotocols=["vii-token", "secret"],
            ) as desktop_ws_1:
                desk_snap = desktop_ws_1.receive_json()
                desk_tr = next(
                    e for e in desk_snap["entities"] if e["type_name"] == "ToolResult"
                )
                assert len(desk_tr["text"]) == 200
                assert service.open_session_store_count == 2

                # Second desktop client shares the existing desktop store without re-subscribing.
                with client.websocket_connect(
                    f"/ws/chat-sync/{sid}", subprotocols=["vii-token", "secret"]
                ) as desktop_ws_2:
                    assert desktop_ws_2.receive_json()["type"] == "full_state"
                    assert len(backend.opens) == 2

        # After all clients disconnect, both per-session stores unsubscribe cleanly.
        assert service.open_session_store_count == 0
        assert set(backend.unsubscribes) == {("th-1", 32), ("th-1", None)}

        # 2. Client writes on /ws/chat-sync are rejected (4403); unknown session closes with 4404.
        with client.websocket_connect(
            f"/ws/chat-sync/{sid}", subprotocols=["vii-token", "secret"]
        ) as ro_ws:
            assert ro_ws.receive_json()["type"] == "full_state"
            ro_ws.send_json({"type": "delta", "seq": 1, "base_seq": 0, "delta": {}})
            with pytest.raises(WebSocketDisconnect) as ro_exc:
                ro_ws.receive_json()
            assert ro_exc.value.code == 4403

        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(
                "/ws/chat-sync/t3:nope", subprotocols=["vii-token", "secret"]
            ) as ws:
                ws.receive_json()
        assert exc.value.code == 4404

        with client.websocket_connect(
            "/ws/agent-rpc", subprotocols=["vii-token", "secret"]
        ) as rpc_ws:
            rpc_ws.send_json(
                {
                    "id": 1,
                    "method": "create_session",
                    "params": {"working_directory": "/tmp/demo"},
                }
            )
            assert rpc_ws.receive_json() == {
                "id": 1,
                "result": {"session_id": "t3:created:/tmp/demo"},
            }
            rpc_ws.send_text("not-json")
            assert rpc_ws.receive_json()["error"]["code"] == "invalid_request"


def test_agent_sync_ws_enforces_token_and_hydrates(monkeypatch):
    from assistant.server import routes as routes_mod

    state: dict[str, AgentSessionService] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service = AgentSessionService()
        service.store.insert_one(
            AgentSession(
                id="ahp:s1",
                backend="ahp",
                external_id="s1",
                title="Demo",
                status="idle",
                can_approve=False,
            )
        )
        state["service"] = service
        monkeypatch.setattr(routes_mod, "PAGE_TOKEN", "secret")
        monkeypatch.setattr(routes_mod.vii, "_agent_sessions", service)
        monkeypatch.setattr(
            routes_mod.vii,
            "_agent_sync_endpoint",
            StarletteSyncEndpoint(service.store, role="authority"),
        )
        yield
        await service.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(routes_mod.router)

    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(
                "/ws/agent-sync", subprotocols=["vii-token", "wrong"]
            ) as ws:
                ws.receive_json()
        assert exc.value.code == 4401

        with client.websocket_connect(
            "/ws/agent-sync", subprotocols=["vii-token", "secret"]
        ) as ws:
            msg = ws.receive_json()
            assert msg["type"] == "full_state"
            assert any(e["id"] == "ahp:s1" for e in msg["entities"])

            # Client attempting to mutate roster capabilities is rejected with 4403.
            ws.send_json(
                {
                    "type": "delta",
                    "seq": 1,
                    "base_seq": 0,
                    "delta": {
                        "ahp:s1": [
                            "ahp:s1",
                            {"can_approve": False},
                            {"can_approve": True},
                        ]
                    },
                }
            )
            with pytest.raises(WebSocketDisconnect) as ro_exc:
                ws.receive_json()
            assert ro_exc.value.code == 4403

        # Confirm the tampered capability was never applied to the roster store.
        with client.websocket_connect(
            "/ws/agent-sync", subprotocols=["vii-token", "secret"]
        ) as verify_ws:
            snap = verify_ws.receive_json()
            sess = next(e for e in snap["entities"] if e["id"] == "ahp:s1")
            assert sess["can_approve"] is False


def test_context_authority_guard_rollback_and_reconnect(tmp_path: Path, monkeypatch):
    """Invalid local writes roll back before downstream callbacks; reconnect switches the bypass token."""
    from types import SimpleNamespace

    from assistant.inference.context import ContextManager, TextMessage
    from assistant.services import project_manager as pm_mod

    downstream: list[Delta] = []
    monkeypatch.setattr(
        pm_mod,
        "handle_hybrid_context_delta",
        lambda _svc, delta, _origin=None: downstream.append(delta),
    )

    ctx_mgr = ContextManager()
    pm = pm_mod.ViiProjectManager(tmp_path, context_manager=ctx_mgr)
    msg = TextMessage(
        id="m1", text="hi", origin="assistant", request={"completed": False}
    )
    ctx_mgr._store.insert_one(msg)
    downstream.clear()

    # 1. Local write to server-owned request.completed raises, rolls back, and never fires downstream.
    completed = attrs.evolve(msg, request={"completed": True, "result": "ok"})
    bad_delta = Delta.from_changes([Change.update(msg, completed)])
    with pytest.raises(ValueError, match="vii-assistant"):
        ctx_mgr._store.apply_delta(bad_delta)
    assert ctx_mgr._store.find_one(id="m1").request == {"completed": False}
    assert downstream == []

    # 2. Foreign same-name Origin still triggers guard; active _sync_client.origin bypasses it.
    first_origin = Origin("websocket")
    second_origin = Origin("websocket")
    pm._sync_client = SimpleNamespace(origin=first_origin)  # type: ignore[assignment]
    with pytest.raises(ValueError, match="vii-assistant"):
        ctx_mgr._store.apply_delta(bad_delta, origin=second_origin)
    assert downstream == []

    ctx_mgr._store.apply_delta(bad_delta, origin=first_origin)
    assert ctx_mgr._store.find_one(id="m1").request["completed"] is True
    assert len(downstream) == 1

    # 3. After reconnect replaces _sync_client, old token is rejected and new token bypasses.
    pm._sync_client = SimpleNamespace(origin=second_origin)  # type: ignore[assignment]
    updated = attrs.evolve(completed, request={"completed": True, "result": "v2"})
    next_delta = Delta.from_changes([Change.update(completed, updated)])
    with pytest.raises(ValueError, match="vii-assistant"):
        ctx_mgr._store.apply_delta(next_delta, origin=first_origin)
    ctx_mgr._store.apply_delta(next_delta, origin=second_origin)
    assert ctx_mgr._store.find_one(id="m1").request["result"] == "v2"

"""Workflow tests for the agent control plane (Phase 2 & Phase 3)."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import attrs
import pytest
import websockets
from fastapi import FastAPI, WebSocket
from sivkit.storage.change import Change
from sivkit.storage.delta import Delta
from sivkit.storage.origin import Origin
from sivkit.storage.starlette_sync import StarletteSyncEndpoint
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from assistant.agents.ahp_backend import AhpBackend
from assistant.agents.service import (
    AgentSessionService,
    permission_entity_id,
    session_entity_id,
)
from assistant.model.agent_control import (
    PHONE_COMMAND_ID,
    AgentSession,
    PermissionDecision,
    PermissionRequest,
    PhoneCommand,
)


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

        # 2. Unrelated origins are ignored; configured remote PhoneCommand(prompt)
        #    dispatches chat/turnStarted and streams reply into last_message.
        remote = Origin("websocket")
        foreign = Origin("websocket")
        service.set_remote_origin_filter(lambda o: o is remote)
        ignored_cmd = PhoneCommand(
            id=PHONE_COMMAND_ID, seq=1, session_id=sid, kind="prompt", text="Ignored"
        )
        service.store.apply_delta(
            Delta.from_changes([Change.create(ignored_cmd)]), origin=foreign
        )
        await asyncio.sleep(0.02)
        assert host.dispatched == []

        cmd = PhoneCommand(
            id=PHONE_COMMAND_ID, seq=2, session_id=sid, kind="prompt", text="Run tests"
        )
        service.store.apply_delta(
            Delta.from_changes([Change.update(ignored_cmd, cmd)]), origin=remote
        )
        await _wait_for(lambda: len(host.dispatched) == 1)
        channel, action = host.dispatched[0]
        assert channel == "ahp-chat:/c1"
        assert action["type"] == "chat/turnStarted"
        assert action["message"]["text"] == "Run tests"
        turn_id = action["turnId"]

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

        # 3. Tool-call confirmation creates PermissionRequest; remote PermissionDecision resolves & clears it.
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

        decision = PermissionDecision(
            id=f"decision:{pid}", permission_id=pid, decision="approve", note="go ahead"
        )
        service.store.apply_delta(
            Delta.from_changes([Change.create(decision)]), origin=remote
        )
        await _wait_for(
            lambda: len(host.dispatched) == 2 and service.store.find_one(id=pid) is None
        )
        assert host.dispatched[1][1] == {
            "type": "chat/toolCallConfirmationResponse",
            "requestId": "req-42",
            "approved": True,
            "reason": "go ahead",
        }

        # 4. Remote PhoneCommand(cancel) dispatches chat/turnCancelled.
        cancel_cmd = attrs.evolve(cmd, seq=3, kind="cancel", text="")
        service.store.apply_delta(
            Delta.from_changes([Change.update(cmd, cancel_cmd)]), origin=remote
        )
        await _wait_for(lambda: len(host.dispatched) == 3)
        assert host.dispatched[2][1]["type"] == "chat/turnCancelled"
        assert host.dispatched[2][1]["turnId"] == turn_id
    finally:
        await service.stop()
        await host.stop()


def test_agent_sync_ws_enforces_token_and_hydrates():
    endpoint_holder: list[StarletteSyncEndpoint] = []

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
            )
        )
        endpoint_holder.append(StarletteSyncEndpoint(service.store, role="authority"))
        yield

    app = FastAPI(lifespan=lifespan)

    @app.websocket("/ws/agent-sync")
    async def ws_route(websocket: WebSocket):
        subprotocols = websocket.scope.get("subprotocols") or []
        token = (
            subprotocols[1]
            if len(subprotocols) >= 2 and subprotocols[0] == "vii-token"
            else ""
        )
        if token != "secret":
            await websocket.close(code=4401, reason="Unauthorized")
            return
        await endpoint_holder[0].serve(websocket, subprotocol="vii-token")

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
            ws.close()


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

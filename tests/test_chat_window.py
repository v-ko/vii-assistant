"""Workflow tests for Vii desktop Chat window pop-out, zoom, T3 state RPCs, and /sessions/open."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from assistant.agents.backend import SessionInfo
from assistant.agents.service import AgentSessionService
from assistant.agents.t3_backend import T3Backend
from assistant.agents.t3_mapper import map_session_info
from assistant.components.chat_window.actions import (
    open_chat_session,
    set_chat_popped_out,
    set_zoom_factor,
)
from assistant.components.chat_window.controller import (
    ChatWindowController,
    ChatWindowZoomFilter,
    load_saved_zoom_factor,
)
from assistant.components.chat_window.hub import DesktopChatHub
from assistant.components.chat_window.view_state import (
    DEFAULT_ZOOM_FACTOR,
    MAX_ZOOM_FACTOR,
    MIN_ZOOM_FACTOR,
    ChatWindowViewState,
)
from assistant.facade import vii
from assistant.server.desktop_server import create_desktop_app
from assistant.web.page_token import DESKTOP_CHAT_TOKEN, PAGE_TOKEN


class _FakeTerminalState:
    def __init__(self) -> None:
        self.visible = False


def test_chat_window_popout_open_session_zoom_and_persistence(tmp_path: Path) -> None:
    from PySide6.QtCore import QObject, QPoint, QPointF, QSettings, Qt
    from PySide6.QtGui import QWheelEvent

    ini_path = tmp_path / "vii_chat_zoom.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)
    assert load_saved_zoom_factor(settings) == DEFAULT_ZOOM_FACTOR

    term = _FakeTerminalState()
    state = ChatWindowViewState()
    controller = ChatWindowController(state, settings=settings)

    raises: list[bool] = []
    feedback: list[float] = []
    state.raiseRequested.connect(lambda: raises.append(True))
    state.zoomFeedbackRequested.connect(feedback.append)

    # Opening a session while docked selects it and shows the drop-down terminal
    open_chat_session(term, state, "t3:thr-alpha")
    assert state.selectedSessionId == "t3:thr-alpha"
    assert term.visible is True
    assert raises == []

    # Popping out raises the detached window; subsequent open_chat_session raises window, not terminal
    term.visible = False
    controller.popOutChat()
    assert state.poppedOut is True
    assert len(raises) == 1

    open_chat_session(term, state, "t3:thr-beta")
    assert state.selectedSessionId == "t3:thr-beta"
    assert term.visible is False
    assert len(raises) == 2

    # Docking hides the detached window
    controller.dockChat()
    assert state.poppedOut is False

    # Zoom steps, bounds clamping, silent restore, and QSettings persistence
    set_zoom_factor(state, 1.25, show_feedback=False)
    assert state.zoomFactor == 1.25
    assert feedback == []

    controller.zoomIn()
    assert state.zoomFactor == 1.5
    controller.zoomOut()
    assert state.zoomFactor == 1.25
    settings.sync()
    assert (
        load_saved_zoom_factor(QSettings(str(ini_path), QSettings.Format.IniFormat))
        == 1.25
    )

    controller.setZoomFactor(99.0)
    assert state.zoomFactor == MAX_ZOOM_FACTOR
    controller.setZoomFactor(0.01)
    assert state.zoomFactor == MIN_ZOOM_FACTOR
    controller.resetZoom()
    assert state.zoomFactor == DEFAULT_ZOOM_FACTOR

    # Ctrl+wheel zooms and consumes; plain scroll passes through
    now = [10.0]
    host = QObject()
    zoom_filter = ChatWindowZoomFilter(host, state, clock=lambda: now[0])  # type: ignore[arg-type]

    def _wheel(dy: int, mods: Qt.KeyboardModifier) -> QWheelEvent:
        return QWheelEvent(
            QPointF(100, 100),
            QPointF(100, 100),
            QPoint(0, 0),
            QPoint(0, dy),
            Qt.MouseButton.NoButton,
            mods,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )

    assert (
        zoom_filter.eventFilter(host, _wheel(120, Qt.KeyboardModifier.NoModifier))
        is False
    )
    assert state.zoomFactor == 1.0
    assert (
        zoom_filter.eventFilter(host, _wheel(120, Qt.KeyboardModifier.ControlModifier))
        is True
    )
    assert state.zoomFactor == 1.1
    assert (
        zoom_filter.eventFilter(host, _wheel(-120, Qt.KeyboardModifier.ControlModifier))
        is True
    )
    assert state.zoomFactor == 1.0


def test_desktop_chat_hub_rpc_and_http_open_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    term = _FakeTerminalState()
    chat_state = ChatWindowViewState()
    opened_urls: list[str] = []

    from types import SimpleNamespace

    fake_app = SimpleNamespace(terminal_state=term, chat_state=chat_state)

    # Run scheduled sivkit.call_delayed immediately in this unit test
    scheduled: list[tuple[Any, list[Any]]] = []

    def _immediate_call_delayed(
        fn: Any, _delay: Any, args: list[Any] | None = None
    ) -> None:
        scheduled.append((fn, list(args or [])))
        fn(*(args or []))

    monkeypatch.setattr("sivkit.call_delayed", _immediate_call_delayed)
    monkeypatch.setattr(vii, "_app", fake_app)

    svc = AgentSessionService()
    svc._on_backend_sessions_listed(
        "t3",
        [
            SessionInfo(
                external_id="thr-123",
                title="Test Thread",
                status="idle",
                provider="codex",
                working_directory="/tmp/repo",
                modified_at="2026-12-17T10:00:00Z",
            ),
            SessionInfo(
                external_id="thread:delegated-task:abc",
                title="Delegated Thread",
                status="idle",
                provider="codex",
                working_directory="/tmp/repo",
                modified_at="2026-12-17T10:01:00Z",
            ),
        ],
    )
    monkeypatch.setattr(vii, "_agent_sessions", svc)

    hub = DesktopChatHub(
        chat_state, open_url_fn=lambda url: (opened_urls.append(url), True)[1]
    )
    monkeypatch.setattr(vii, "_desktop_chat_hub", hub)

    # Desktop RPCs update selection, pop-out state, and open external URL
    res = asyncio.run(
        hub.handle_rpc(
            {
                "id": "1",
                "method": "desktop.set_popped_out",
                "params": {"popped_out": True, "session_id": "t3:thr-123"},
            }
        )
    )
    assert res["result"] == {"selected_session_id": "t3:thr-123", "popped_out": True}
    assert chat_state.poppedOut is True

    res_open = asyncio.run(
        hub.handle_rpc(
            {
                "id": "2",
                "method": "desktop.open_session_external",
                "params": {"session_id": "t3:thr-123"},
            },
            get_session_open_url=lambda sid: f"t3code://threads/env-1/{sid.split(':', 1)[1]}",
        )
    )
    assert res_open["result"]["ok"] is True
    assert opened_urls == ["t3code://threads/env-1/thr-123"]

    set_chat_popped_out(chat_state, False, raise_window=False)

    # HTTP POST /sessions/open enforces bearer auth, handles colon-containing T3 IDs, and 404s missing sessions
    app = create_desktop_app(mount_web_app=False)

    async def _exercise_http() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1"
        ) as client:
            unauth = await client.post(
                "/sessions/open", json={"session_id": "t3:thr-123"}
            )
            assert unauth.status_code == 401

            resp = await client.post(
                "/sessions/open",
                json={"session_id": "thr-123"},
                headers={"Authorization": f"Bearer {PAGE_TOKEN}"},
            )
            assert resp.status_code == 200
            assert resp.json() == {
                "ok": True,
                "session_id": "t3:thr-123",
                "found": True,
                "popped_out": False,
            }

            # Delegated T3 thread IDs containing ':' still normalize to t3:<thread_id>
            resp_del = await client.post(
                "/sessions/open",
                json={"session_id": "thread:delegated-task:abc"},
                headers={"Authorization": f"Bearer {PAGE_TOKEN}"},
            )
            assert resp_del.status_code == 200
            assert resp_del.json()["session_id"] == "t3:thread:delegated-task:abc"

            # Unknown/archived session returns 404 instead of opening a blank chat
            resp_missing = await client.post(
                "/sessions/open",
                json={"session_id": "t3:nonexistent"},
                headers={"Authorization": f"Bearer {PAGE_TOKEN}"},
            )
            assert resp_missing.status_code == 404

            # GET /sessions/state enforces bearer auth and returns selected_session_id + popped_out
            resp_state_unauth = await client.get("/sessions/state")
            assert resp_state_unauth.status_code == 401

            resp_state = await client.get(
                "/sessions/state",
                headers={"Authorization": f"Bearer {PAGE_TOKEN}"},
            )
            assert resp_state.status_code == 200
            assert resp_state.json() == {
                "selected_session_id": "t3:thread:delegated-task:abc",
                "popped_out": False,
            }

    asyncio.run(_exercise_http())
    assert chat_state.selectedSessionId == "t3:thread:delegated-task:abc"
    assert term.visible is True

    # /ws/agent-rpc blocks desktop.* RPCs for phone-style clients without desktop_token
    from starlette.testclient import TestClient

    with TestClient(app, base_url="http://127.0.0.1:51177") as ws_client:
        # Read-only /ws/chat-state works with PAGE_TOKEN alone and receives initial + live updates
        with ws_client.websocket_connect(
            "ws://127.0.0.1:51177/ws/chat-state",
            subprotocols=["vii-token", PAGE_TOKEN],
        ) as obs_ws:
            obs_init = obs_ws.receive_json()
            assert obs_init == {
                "event": "desktop.chat_state",
                "params": {
                    "selected_session_id": "t3:thread:delegated-task:abc",
                    "popped_out": False,
                },
            }

            with ws_client.websocket_connect(
                "ws://127.0.0.1:51177/ws/agent-rpc",
                subprotocols=["vii-token", PAGE_TOKEN],
            ) as phone_ws:
                phone_ws.send_json(
                    {
                        "id": "p1",
                        "method": "desktop.set_popped_out",
                        "params": {"popped_out": True},
                    }
                )
                denied = phone_ws.receive_json()
                assert denied["error"]["code"] == "forbidden"
                assert chat_state.poppedOut is False

            with ws_client.websocket_connect(
                f"ws://127.0.0.1:51177/ws/agent-rpc?desktop_token={DESKTOP_CHAT_TOKEN}",
                subprotocols=["vii-token", PAGE_TOKEN],
            ) as desktop_ws:
                init_ev = desktop_ws.receive_json()
                assert init_ev["event"] == "desktop.chat_state"
                assert (
                    init_ev["params"]["selected_session_id"]
                    == "t3:thread:delegated-task:abc"
                )

                def _recv_rpc_reply(ws: Any, expected_id: str) -> dict[str, Any]:
                    for _ in range(5):
                        msg = ws.receive_json()
                        if msg.get("id") == expected_id:
                            return msg
                    raise AssertionError(f"Did not receive RPC reply for {expected_id}")

                desktop_ws.send_json(
                    {
                        "id": "d0",
                        "method": "desktop.select_session",
                        "params": {"session_id": "t3:thr-123"},
                    }
                )
                sel_msg = _recv_rpc_reply(desktop_ws, "d0")
                assert sel_msg["result"]["selected_session_id"] == "t3:thr-123"

                obs_sel = obs_ws.receive_json()
                assert obs_sel == {
                    "event": "desktop.chat_state",
                    "params": {
                        "selected_session_id": "t3:thr-123",
                        "popped_out": False,
                    },
                }

                desktop_ws.send_json(
                    {
                        "id": "d1",
                        "method": "desktop.set_popped_out",
                        "params": {"popped_out": True},
                    }
                )
                ok_msg = _recv_rpc_reply(desktop_ws, "d1")
                assert ok_msg["result"]["popped_out"] is True

                obs_pop = obs_ws.receive_json()
                assert obs_pop["params"]["popped_out"] is True


def test_t3_thread_state_updates_and_unread_mapping(tmp_path: Path) -> None:
    # Unread derives from latestRunCompletedAt > pinnedAt (manualReadAt), ignoring lastVisitedAt
    info_unread = map_session_info(
        {
            "id": "thr-1",
            "title": "Demo",
            "status": "idle",
            "latestRunCompletedAt": "2026-12-17T10:05:00Z",
            "lastVisitedAt": "2026-12-17T10:09:00Z",
            "pinnedAt": "2026-12-17T10:00:00Z",
        },
        {},
    )
    assert info_unread.unread is True
    assert info_unread.pinned is False

    info_read = map_session_info(
        {
            "id": "thr-1",
            "title": "Demo",
            "status": "idle",
            "latestRunCompletedAt": "2026-12-17T10:05:00Z",
            "lastVisitedAt": "2026-12-17T10:00:00Z",
            "pinnedAt": "2026-12-17T10:06:00Z",
        },
        {},
    )
    assert info_read.unread is False
    assert info_read.pinned is False

    # T3Backend dispatches settle/unsettle/snooze/unsnooze/visit(pin)/mark_unread(unpin)
    class _FakeConn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def request(self, tag: str, payload: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((tag, payload))
            return {}

    class _NoopEvents:
        def __getattr__(self, _name: str) -> Any:
            return lambda *_a, **_kw: None

    (tmp_path / "userdata").mkdir(parents=True)
    (tmp_path / "userdata" / "environment-id").write_text(
        "env-local-1\n", encoding="utf-8"
    )

    backend = T3Backend(_NoopEvents(), t3_home=tmp_path)  # type: ignore[arg-type]
    fake_conn = _FakeConn()
    backend._connection = fake_conn  # type: ignore[assignment]
    backend._threads["thr-1"] = {
        "id": "thr-1",
        "latestRunCompletedAt": "2026-12-17T10:05:00Z",
    }

    async def _run_all() -> None:
        for act in ("settle", "unsettle", "snooze", "unsnooze", "visit", "mark_unread"):
            await backend.update_thread_state("thr-1", act)
        # Re-marking Read on an already-pinned thread unpins first to refresh pinnedAt
        backend._threads["thr-1"]["pinnedAt"] = "2026-12-17T10:00:00Z"
        await backend.update_thread_state("thr-1", "visit")

    asyncio.run(_run_all())
    types = [payload["type"] for _tag, payload in fake_conn.calls]
    assert types == [
        "thread.settle",
        "thread.unsettle",
        "thread.snooze",
        "thread.unsnooze",
        "thread.pin",
        "thread.unpin",
        "thread.unpin",
        "thread.pin",
    ]
    assert backend.open_url("thr-1") == "t3code://threads/env-local-1/thr-1"

"""Workflow test for ScreenShareService, MCP `vii_get_screenshot`, and desktop chat staging."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from sivkit.storage.blob_store import BlobStore
from starlette.testclient import TestClient

from assistant.agents.service import AgentSessionService
from assistant.agents.voice_replies import VoiceReplyService
from assistant.facade import vii
from assistant.server import routes
from assistant.server.desktop_server import _LoopbackHostMiddleware
from assistant.services.screen_share import CapturedImage, ScreenShareService


class _FakeSynth:
    async def synthesize(self, text: str, *, voice: str | None = None) -> Any:
        raise NotImplementedError


def test_screen_share_mcp_access_control_and_desktop_staging_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise MCP screenshot access-code gating (enable/rotate/revoke) and one-shot chat staging."""
    fake_png = b"\x89PNG\r\n\x1a\nFAKE_SCREENSHOT_BYTES"
    capture_calls: list[tuple[str, int]] = []

    async def fake_capture(screen_name: str, max_width: int) -> CapturedImage:
        capture_calls.append((screen_name, max_width))
        return CapturedImage(
            data=fake_png,
            mime="image/png",
            width=1280,
            height=720,
            screen_name=screen_name or "DP-1",
        )

    blob_store = BlobStore(tmp_path / "blobs")
    screen_share = ScreenShareService(capture_fn=fake_capture, initial_screen="DP-1")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        sessions = AgentSessionService()
        voice = VoiceReplyService(sessions, blob_store, synthesizer=_FakeSynth())
        monkeypatch.setattr(routes, "PAGE_TOKEN", "secret")
        monkeypatch.setattr(routes, "DESKTOP_CHAT_TOKEN", "desktop-secret")
        monkeypatch.setattr(vii, "_chat_blobs", blob_store)
        monkeypatch.setattr(vii, "_agent_sessions", sessions)
        monkeypatch.setattr(vii, "_voice_replies", voice)
        monkeypatch.setattr(vii, "_screen_share", screen_share)
        yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(_LoopbackHostMiddleware)
    app.include_router(routes.router)

    def _mcp_call(
        client: TestClient, method: str, params: dict[str, Any] | None = None
    ):
        resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
        )
        assert resp.status_code == 200
        return resp.json()["result"]

    with TestClient(app, base_url="http://127.0.0.1:51177") as client:
        # 1. MCP tools/list advertises vii_get_screenshot alongside voice tools.
        tools = _mcp_call(client, "tools/list")["tools"]
        tool_names = {t["name"] for t in tools}
        assert "vii_get_screenshot" in tool_names

        # 2. Before sharing is enabled, any access_code is rejected with isError=True.
        denied = _mcp_call(
            client,
            "tools/call",
            {"name": "vii_get_screenshot", "arguments": {"access_code": "wrong"}},
        )
        assert denied["isError"] is True
        assert capture_calls == []

        # 3. Enabling live sharing generates a code that returns an MCP image block + metadata.
        grant = screen_share.enable("HDMI-1")
        assert grant.enabled and grant.access_code.startswith("vii-scr-")
        ok = _mcp_call(
            client,
            "tools/call",
            {
                "name": "vii_get_screenshot",
                "arguments": {"access_code": grant.access_code, "max_width": 1280},
            },
        )
        assert ok.get("isError") is not True
        assert ok["content"][0]["type"] == "image"
        assert ok["content"][0]["mimeType"] == "image/png"
        assert base64.b64decode(ok["content"][0]["data"]) == fake_png
        assert capture_calls[-1] == ("HDMI-1", 1280)

        # 4. Rotating the code immediately invalidates the old key and accepts the new key.
        old_code = grant.access_code
        rotated = screen_share.rotate_code()
        assert rotated.access_code != old_code
        stale = _mcp_call(
            client,
            "tools/call",
            {"name": "vii_get_screenshot", "arguments": {"access_code": old_code}},
        )
        assert stale["isError"] is True
        ok2 = _mcp_call(
            client,
            "tools/call",
            {
                "name": "vii_get_screenshot",
                "arguments": {"access_code": rotated.access_code},
            },
        )
        assert ok2["content"][0]["type"] == "image"

        # 5. Revoking cuts off access immediately.
        screen_share.revoke()
        revoked = _mcp_call(
            client,
            "tools/call",
            {
                "name": "vii_get_screenshot",
                "arguments": {"access_code": rotated.access_code},
            },
        )
        assert revoked["isError"] is True

        # 6. One-shot chat attach stores screenshot in BlobStore and pushes desktop.stage_attachment over desktop /ws/agent-rpc.
        with client.websocket_connect(
            "ws://127.0.0.1:51177/ws/agent-rpc?desktop_token=desktop-secret",
            subprotocols=["vii-token", "secret"],
        ) as ws:
            import asyncio

            res = asyncio.run(
                screen_share.capture_for_chat(blob_store, screen_name="DP-2")
            )
            assert res["delivered"] == 1
            event_msg = ws.receive_json()
            assert event_msg["event"] == "desktop.stage_attachment"
            att = event_msg["params"]["attachment"]
            assert att["mime"] == "image/png"
            assert att["width"] == 1280
            assert blob_store.get_path(att["path"]).read_bytes() == fake_png

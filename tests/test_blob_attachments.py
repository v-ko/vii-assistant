"""Workflow test for chunked binary /ws/blobs transfer, path safety, and attachment prompt dispatch."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from sivkit.storage.blob_store import BlobStore
from starlette.testclient import TestClient

from assistant.agents.backend import BackendCapabilities, SessionInfo
from assistant.agents.service import AgentSessionService, session_entity_id
from assistant.agents.t3_backend import T3Backend
from assistant.facade import vii
from assistant.server import routes
from assistant.server.desktop_server import _LoopbackHostMiddleware


class _RecordingBackend:
    name = "t3"
    capabilities = BackendCapabilities(has_history=True)

    def __init__(self) -> None:
        self.prompts: list[tuple[str, str, list[dict[str, Any]] | None]] = []

    async def run(self) -> None:
        pass

    async def send_prompt(
        self,
        external_id: str,
        text: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        self.prompts.append((external_id, text, attachments))
        return "turn-1"

    async def fetch_attachment(self, attachment_id: str) -> tuple[bytes, str]:
        return b"t3-image-bytes:" + attachment_id.encode("ascii"), "image/png"


def test_blobs_ws_and_attachment_prompt_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blob_store = BlobStore(tmp_path / "blobs")
    backend = _RecordingBackend()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        service = AgentSessionService()
        service.set_backend(backend)  # type: ignore[arg-type]
        service.sessions_listed(
            [
                SessionInfo(
                    external_id="th-1",
                    title="Main",
                    status="idle",
                    provider="antigravity",
                    working_directory="/proj",
                    modified_at="2026-12-05T20:00:00Z",
                    pinned=True,
                    settled=False,
                )
            ]
        )
        monkeypatch.setattr(routes, "PAGE_TOKEN", "secret")
        monkeypatch.setattr(vii, "_chat_blobs", blob_store)
        monkeypatch.setattr(vii, "_agent_sessions", service)
        yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(_LoopbackHostMiddleware)
    app.include_router(routes.router)
    with TestClient(app, base_url="http://127.0.0.1:51177") as client:
        # 1. Chunked binary upload stores deduplicated file in BlobStore and returns hash + path.
        payload = bytes(range(256)) * 100  # 25.6 KiB (> 1 chunk)
        with client.websocket_connect(
            "ws://127.0.0.1:51177/ws/blobs", subprotocols=["vii-token", "secret"]
        ) as ws:
            ws.send_json(
                {
                    "op": "put",
                    "id": "u1",
                    "path": "photo.jpg",
                    "mime": "image/jpeg",
                    "size": len(payload),
                }
            )
            ws.send_bytes(payload[:16384])
            ws.send_bytes(payload[16384:])
            ws.send_json({"op": "end", "id": "u1"})
            ack = ws.receive_json()
            assert ack["op"] == "ok"
            assert ack["id"] == "u1"
            assert ack["path"].endswith(".jpg")
            assert ack["hash"]
            rel_path = ack["path"]

            # 2. Chunked download streams meta + binary chunks + end matching uploaded bytes.
            ws.send_json({"op": "get", "id": "g1", "path": rel_path})
            meta = ws.receive_json()
            assert meta == {
                "op": "meta",
                "id": "g1",
                "mime": "image/jpeg",
                "size": len(payload),
            }
            chunks = bytearray()
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    chunks.extend(msg["bytes"])
                else:
                    end = routes.json.loads(msg["text"])
                    assert end == {"op": "end", "id": "g1"}
                    break
            assert bytes(chunks) == payload

            # 3. Path traversal is rejected; t3: attachment IDs proxy through backend.
            ws.send_json({"op": "get", "id": "bad", "path": "../../etc/passwd"})
            err = ws.receive_json()
            assert err["op"] == "error"

            ws.send_json({"op": "get", "id": "t3g", "path": "t3:att-99"})
            t3_meta = ws.receive_json()
            assert t3_meta["mime"] == "image/png"
            t3_bytes = ws.receive_bytes()
            assert t3_bytes == b"t3-image-bytes:att-99"
            assert ws.receive_json() == {"op": "end", "id": "t3g"}

        # 4. Image-only send_prompt RPC forwards attachment refs cleanly to the backend.
        sid = session_entity_id("t3", "th-1")
        resp = client.post(
            "/agent/rpc",
            headers={"Authorization": "Bearer secret"},
            json={
                "id": "r1",
                "method": "send_prompt",
                "params": {
                    "session_id": sid,
                    "text": "",
                    "attachments": [
                        {
                            "hash": ack["hash"],
                            "path": rel_path,
                            "mime": "image/jpeg",
                            "width": 800,
                            "height": 600,
                            "byte_size": len(payload),
                        }
                    ],
                },
            },
        )
        assert resp.status_code == 200
        assert resp.json()["result"] == {"turn_id": "turn-1"}
        assert len(backend.prompts) == 1
        assert backend.prompts[0][0] == "th-1"
        assert backend.prompts[0][1] == ""
        assert backend.prompts[0][2] and backend.prompts[0][2][0]["path"] == rel_path


@pytest.mark.asyncio
async def test_t3_backend_fetch_attachment_reads_local_userdata_and_blocks_traversal(
    tmp_path: Path,
) -> None:
    att_dir = tmp_path / "userdata" / "attachments"
    att_dir.mkdir(parents=True)
    img_bytes = b"\xff\xd8\xff\xe0fake-jpeg"
    (att_dir / "thread-1-att-2.jpg").write_bytes(img_bytes)

    t3 = T3Backend(AgentSessionService(), t3_home=tmp_path)
    data, mime = await t3.fetch_attachment("thread-1-att-2")
    assert data == img_bytes
    assert mime == "image/jpeg"

    with pytest.raises(ValueError):
        await t3.fetch_attachment("../secret")

    with pytest.raises(FileNotFoundError):
        await t3.fetch_attachment("missing-id")

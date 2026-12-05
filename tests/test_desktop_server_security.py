"""Workflow test for localhost DesktopServer security boundaries and config file permissions."""

from __future__ import annotations

import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from assistant.server import command_client, routes
from assistant.server.desktop_server import create_desktop_app
from assistant.services import config_file_adapter


def test_desktop_server_auth_host_guard_and_file_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes, "PAGE_TOKEN", "test-secret-token")

    # 1. Desktop token persistence uses 0o600 and removes only matching tokens.
    token_file = tmp_path / "cfg" / "desktop-token"
    command_client.write_desktop_token("test-secret-token", token_file)
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert command_client.read_desktop_token(token_file) == "test-secret-token"
    command_client.remove_desktop_token("different-token", token_file)
    assert token_file.exists()
    command_client.remove_desktop_token("test-secret-token", token_file)
    assert not token_file.exists()

    # 2. ConfigFileAdapter writes config.json with 0o600 permissions inside a 0o700 dir.
    cfg_dir = tmp_path / "vii-cfg"
    cfg_file = cfg_dir / "config.json"
    monkeypatch.setattr(config_file_adapter, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(config_file_adapter, "CONFIG_FILE", cfg_file)
    entity = SimpleNamespace(
        capture_screen="",
        selected_model="",
        max_new_tokens=4096,
        transcription={"input_device": ""},
        phone={
            "service": "wss://example.org",
            "account": "u@example.org",
            "password": "pw",
        },
        agent_defaults={},
        inference_server_url="",
    )
    store = SimpleNamespace(find_one=lambda id: entity if id == "app-config" else None)
    adapter = object.__new__(config_file_adapter.ConfigFileAdapter)
    adapter._store = store
    adapter._flush()
    assert stat.S_IMODE(cfg_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

    # 3. DesktopServer blocks non-loopback Host headers (DNS rebinding) and unauthenticated actions.
    scheduled: list[object] = []
    monkeypatch.setattr(
        routes.sivkit, "call_delayed", lambda fn, *_a, **_kw: scheduled.append(fn)
    )

    app = create_desktop_app(mount_web_app=False)
    with TestClient(app, base_url="http://127.0.0.1:51177") as client:
        # DNS-rebinding Host is rejected even on /health.
        assert (
            client.get("/health", headers={"Host": "evil.example:51177"}).status_code
            == 403
        )
        # Loopback /health succeeds without a token.
        assert client.get("/health").status_code == 200

        # Action and push routes reject missing or wrong bearer tokens.
        assert client.post("/toggle_recording").status_code == 401
        assert client.get("/phone/push/status").status_code == 401
        assert (
            client.post(
                "/phone/push", json={"type": "alert", "title": "hi"}
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/toggle_recording", headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        assert not scheduled

        # Valid bearer token on loopback succeeds.
        ok = client.post(
            "/toggle_recording", headers={"Authorization": "Bearer test-secret-token"}
        )
        assert ok.status_code == 200
        assert len(scheduled) == 1

"""Focused tests for Vii's UpdateStatusViewState and desktop /update/* routes."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

from sivkit.updater import BuildInfo, UpdateClient, UpdateStatus
from sivkit.updater.dev_server import (
    DevAppConfig,
    DevServerConfig,
    DevUpdateRegistry,
    make_http_server,
)
from starlette.testclient import TestClient

from assistant.app.update_status_view_state import UpdateStatusViewState
from assistant.facade import vii
from assistant.server.desktop_server import create_desktop_app


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_update_status_view_state_mirrors_status() -> None:
    vs = UpdateStatusViewState()
    signals: list[bool] = []
    vs.status_changed.connect(lambda: signals.append(True))

    assert not vs.has_action

    vs.apply_status(
        UpdateStatus(
            app="vii-assistant",
            state="update_available",
            running_version="0.1.0",
            running_short_commit="1111111",
            latest_short_commit="2222222",
            branch="main",
            behind=2,
            can_apply=True,
            commit_summary="feat: cool stuff",
            message="2 commits behind",
        )
    )
    assert len(signals) == 1
    assert vs.state == "update_available"
    assert vs.has_action is True
    assert vs.can_apply is True
    assert vs.behind == 2
    assert vs.commit_summary == "feat: cool stuff"

    # Re-applying identical status does not re-emit
    vs.apply_status(
        UpdateStatus(
            app="vii-assistant",
            state="update_available",
            running_version="0.1.0",
            running_short_commit="1111111",
            latest_short_commit="2222222",
            branch="main",
            behind=2,
            can_apply=True,
            commit_summary="feat: cool stuff",
            message="2 commits behind",
        )
    )
    assert len(signals) == 1


def test_desktop_update_routes(tmp_path: Path, monkeypatch) -> None:
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")

    local = tmp_path / "vii-assistant"
    local.mkdir()
    _git(local, "init", "-b", "main")
    _git(local, "config", "user.email", "dev@example.com")
    _git(local, "config", "user.name", "Dev")
    _git(local, "remote", "add", "origin", str(bare))
    (local / "README.md").write_text("vii\n", encoding="utf-8")
    _git(local, "add", ".")
    _git(local, "commit", "-m", "init vii")
    _git(local, "push", "-u", "origin", "main")
    head_sha = _git(local, "rev-parse", "HEAD")

    deploy_sh = tmp_path / "deploy.sh"
    deploy_sh.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    deploy_sh.chmod(0o755)

    cfg = DevServerConfig(
        host="127.0.0.1",
        port=0,
        fetch_interval_seconds=0,
        state_dir=tmp_path / "state",
        apps={
            "vii-assistant": DevAppConfig(
                name="vii-assistant",
                repo_path=local,
                branch="main",
                deploy_cmd=["bash", str(deploy_sh)],
            )
        },
    )
    registry = DevUpdateRegistry(cfg)
    srv = make_http_server(registry, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    registry.base_url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        updater = UpdateClient(
            "vii-assistant",
            BuildInfo(
                version="0.1.0",
                commit="0000000000000000",
                short_commit="0000000",
                branch="main",
                source="git",
            ),
            update_url=f"http://127.0.0.1:{port}/updates/vii-assistant/latest.json",
        )
        monkeypatch.setattr(vii, "_updater", updater)

        app = create_desktop_app()
        client = TestClient(app)
        res = client.get("/update/status?refresh=true", headers={"host": "127.0.0.1:8009"})
        assert res.status_code == 200
        body = res.json()
        assert body["app"] == "vii-assistant"
        assert body["state"] == "restart_required"
        assert body["local_commit"] == head_sha

        apply_res = client.post("/update/apply", json={}, headers={"host": "127.0.0.1:8009"})
        assert apply_res.status_code == 200
        assert apply_res.json()["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()

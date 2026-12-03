#!/usr/bin/env python3
"""Debugging bench for the vii phone control plane and WebRTC data-channel sync.

Modes:
  1. Default: starts a local FastAPI server with a seeded AgentSessionService
     (2 sessions + 1 pending PermissionRequest), /ws/agent-sync, and serves both
     the built phone page (/phone/) and desktop phone-link page (/phone-link/)
     so you can inspect them in desktop Chromium DevTools.
  2. --logcat: tails Android WebView console logs from a USB-connected phone via adb.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from sivkit.storage.starlette_sync import StarletteSyncEndpoint

from assistant.agents.service import AgentSessionService
from assistant.model.agent_control import AgentSession, PermissionRequest

REPO_ROOT = Path(__file__).resolve().parent.parent
PHONE_DIST = REPO_ROOT / "web-app" / "dist-phone"
VII_DIST = REPO_ROOT / "assistant" / "web" / "_web_app_dist"


def tail_logcat() -> None:
    adb = shutil.which("adb")
    if not adb:
        sys.exit("adb not found on PATH")
    print("Streaming Android WebView console logs (Ctrl-C to stop)…")
    proc = subprocess.Popen(
        [adb, "logcat", "-v", "time", "Capacitor/Console:V", "chromium:I", "*:S"],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()


def run_bench(port: int) -> None:
    service = AgentSessionService()
    service.store.insert_one(
        AgentSession(
            id="ahp:demo-1",
            backend="ahp",
            external_id="demo-1",
            title="Fix sync & phone layout",
            status="inputNeeded",
            working_directory="/sync/projects/misli/vii-assistant",
            modified_at="2026-11-24T20:00:00Z",
            last_message="Ready to run tests. Waiting for permission to execute git status.",
        )
    )
    service.store.insert_one(
        AgentSession(
            id="ahp:demo-2",
            backend="ahp",
            external_id="demo-2",
            title="Refactor sivkit store",
            status="idle",
            working_directory="/sync/projects/misli/sivkit",
            modified_at="2026-11-24T19:30:00Z",
            last_message="All 4 unit tests passed.",
        )
    )
    service.store.insert_one(
        PermissionRequest(
            id="perm:ahp:demo-1:req-1",
            session_id="ahp:demo-1",
            request_id="req-1",
            action_summary="Run `git status` in /sync/projects/misli/vii-assistant",
            status="pending",
            created_at="2026-11-24T20:01:00Z",
        )
    )
    endpoint = StarletteSyncEndpoint(service.store, role="authority")

    app = FastAPI(title="Vii Phone Debug Bench")

    @app.websocket("/ws/agent-sync")
    async def agent_sync(websocket: WebSocket, token: str = "") -> None:
        print(f"[bench] /ws/agent-sync connected (token={'set' if token else 'empty'})")
        await endpoint.serve(websocket)
        print("[bench] /ws/agent-sync disconnected")

    if PHONE_DIST.is_dir():
        app.mount("/phone", StaticFiles(directory=PHONE_DIST, html=True), name="phone")
    if VII_DIST.is_dir():
        app.mount("/", StaticFiles(directory=VII_DIST, html=True), name="vii")

    print(f"Bench server running at http://127.0.0.1:{port}/phone/")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debug bench for vii phone control plane."
    )
    parser.add_argument("--port", type=int, default=51179)
    parser.add_argument(
        "--logcat", action="store_true", help="Stream Android WebView logs via adb."
    )
    args = parser.parse_args()
    if args.logcat:
        tail_logcat()
    else:
        run_bench(args.port)


if __name__ == "__main__":
    main()

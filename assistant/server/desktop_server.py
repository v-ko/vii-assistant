import asyncio
import logging

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from assistant.constants import WEB_APP_DIST
from assistant.server.command_client import (
    port_is_taken,
    remove_desktop_token,
    write_desktop_token,
)
from assistant.server.routes import router
from assistant.web.page_token import PAGE_TOKEN

log = logging.getLogger(__name__)

_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


def _is_loopback_host(raw_host: str) -> bool:
    host = raw_host.strip().lower()
    if not host:
        return False
    if host.startswith("["):
        end = host.find("]")
        if end == -1:
            return False
        hostname = host[: end + 1]
        rest = host[end + 1 :]
        if rest and (not rest.startswith(":") or not rest[1:].isdigit()):
            return False
        return hostname in _ALLOWED_HOSTS
    hostname, sep, port = host.partition(":")
    if sep and not port.isdigit():
        return False
    return hostname in _ALLOWED_HOSTS


class _LoopbackHostMiddleware:
    """Reject non-loopback Host headers to prevent DNS-rebinding attacks."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            host = ""
            for key, value in scope.get("headers") or ():
                if key.lower() == b"host":
                    host = value.decode("latin1")
                    break
            if not _is_loopback_host(host):
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 4403})
                else:
                    response = PlainTextResponse("Forbidden host", status_code=403)
                    await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_desktop_app(*, mount_web_app: bool = True) -> FastAPI:
    app = FastAPI(title="Screenshot Assistant API")
    app.add_middleware(_LoopbackHostMiddleware)
    app.include_router(router)
    try:
        from assistant.visual.archive import DEFAULT_ARCHIVE_DIR
        from assistant.visual.inspector import AgentVisionState, create_inspector_app

        vision_app = create_inspector_app(
            AgentVisionState(),
            archive_dir=DEFAULT_ARCHIVE_DIR,
            live_upstream_url="http://127.0.0.1:8765",
        )
        app.mount("/agent-vision", vision_app, name="agent_vision")
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not mount /agent-vision inspector: %s", exc)
    if mount_web_app:
        if WEB_APP_DIST.is_dir():
            # Each page is a folder with an index.html, for example /phone-link/.
            app.mount(
                "/", StaticFiles(directory=WEB_APP_DIST, html=True), name="web_app"
            )
        else:
            log.warning(
                "No web page build at %s. Run `npm run build:vii` at the repo root.",
                WEB_APP_DIST,
            )
    return app


class _LoopServer(uvicorn.Server):
    """Uvicorn server scheduled as a task on the Qt/qasync event loop."""

    def install_signal_handlers(self) -> None:
        # main.py already configures SIGINT for Qt.
        pass


class DesktopServer:
    """Runs FastAPI/uvicorn on the Qt/qasync asyncio loop so stores stay single-threaded."""

    def __init__(self, port: int):
        self._port = port
        self.server: _LoopServer | None = None
        self._serve_task: asyncio.Task | None = None

    @property
    def port(self) -> int:
        return self._port

    def start(self) -> None:
        if port_is_taken(self.port):
            raise RuntimeError(f"Port {self.port} is already in use")

        write_desktop_token(PAGE_TOKEN)
        app = create_desktop_app(mount_web_app=True)

        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=self.port,
            log_level="info",
            log_config=None,
            timeout_graceful_shutdown=2,
        )
        self.server = _LoopServer(config=config)
        loop = asyncio.get_event_loop()
        self._serve_task = loop.create_task(self.server.serve())

        print(f"Server started at http://localhost:{self.port}")

    def stop(self) -> None:
        remove_desktop_token(PAGE_TOKEN)
        if self.server is not None:
            self.server.should_exit = True

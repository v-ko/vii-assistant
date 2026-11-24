import asyncio
import logging

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from assistant.constants import WEB_APP_DIST
from assistant.server.command_client import port_is_taken
from assistant.server.routes import router

log = logging.getLogger(__name__)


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

        app = FastAPI(title="Screenshot Assistant API")
        app.include_router(router)
        self._mount_web_app(app)

        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=self.port,
            log_level="info",
            timeout_graceful_shutdown=2,
        )
        self.server = _LoopServer(config=config)
        loop = asyncio.get_event_loop()
        self._serve_task = loop.create_task(self.server.serve())

        print(f"Server started at http://localhost:{self.port}")

    def _mount_web_app(self, app: FastAPI):
        # Serve vii's pages after the router so the API routes win.
        if not WEB_APP_DIST.is_dir():
            log.warning(
                "No web page build at %s. Run `npm run build:vii` at the repo root.",
                WEB_APP_DIST,
            )
            return

        # Each page is a folder with an index.html, for example /phone-link/.
        app.mount("/", StaticFiles(directory=WEB_APP_DIST, html=True), name="web_app")

    def stop(self) -> None:
        if self.server is not None:
            self.server.should_exit = True

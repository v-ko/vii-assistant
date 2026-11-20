import logging
import threading

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from assistant.constants import WEB_APP_DIST
from assistant.server.command_client import port_is_taken
from assistant.server.routes import router

log = logging.getLogger(__name__)


class DesktopServer:
    def __init__(self, port: int):
        self.thread = None
        self._port = port

    @property
    def port(self) -> int:
        return self._port

    def start(self):
        # Check if the port is already in use
        if port_is_taken(self.port):
            raise RuntimeError(f"Port {self.port} is already in use")

        # Create the FastAPI app
        app = FastAPI(title="Screenshot Assistant API")

        # Include the router
        app.include_router(router)
        self._mount_web_app(app)

        # Configure the server
        config = uvicorn.Config(
            app=app, host="127.0.0.1", port=self.port, log_level="info"
        )
        self.server = uvicorn.Server(config=config)

        # Start the server in a thread
        self.thread = threading.Thread(target=self.server.run)
        self.thread.daemon = True
        self.thread.start()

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

    def stop(self):
        if self.thread and self.thread.is_alive():
            self.server.should_exit = True
            self.thread.join()

import logging
import threading

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from assistant.constants import PHONE_PAGE_DIST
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
        # Serve the phone page after the router so the API routes win.
        if not (PHONE_PAGE_DIST / "index.html").exists():
            log.warning(
                "No phone page build at %s. Run `npm run build:desktop` in phone/page.",
                PHONE_PAGE_DIST,
            )
            return

        app.mount(
            "/assets",
            StaticFiles(directory=PHONE_PAGE_DIST / "assets"),
            name="web_app_assets",
        )

        @app.get("/{spa_path:path}", include_in_schema=False)
        async def spa_fallback(spa_path: str):
            candidate = (PHONE_PAGE_DIST / spa_path).resolve()
            if (
                spa_path
                and PHONE_PAGE_DIST in candidate.parents
                and candidate.is_file()
            ):
                return FileResponse(candidate)
            return FileResponse(PHONE_PAGE_DIST / "index.html")

    def stop(self):
        if self.thread and self.thread.is_alive():
            self.server.should_exit = True
            self.thread.join()

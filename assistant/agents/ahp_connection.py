"""JSON-RPC 2.0 client connection to the VS Code agent host (AHP) over a Unix socket."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from websockets.asyncio.client import ClientConnection, unix_connect

log = logging.getLogger(__name__)

ROOT_CHANNEL = "ahp-root://"
PROTOCOL_VERSIONS = ["1.1.0", "1.0.0"]
MAX_MESSAGE_SIZE = 64 * 1024 * 1024
METHOD_NOT_FOUND = -32601


def default_entries_dir() -> Path:
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return config_home / "Code" / "agent-host" / "local-endpoint" / "entries"


@dataclass(frozen=True)
class LocalEndpoint:
    socket_path: str
    token: str
    pid: int
    protocol_version: str


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def find_local_endpoints(entries_dir: Path | None = None) -> list[LocalEndpoint]:
    """Return local endpoints for running agent hosts, newest first."""
    entries_dir = entries_dir or default_entries_dir()
    if not entries_dir.is_dir():
        return []
    found: list[tuple[float, LocalEndpoint]] = []
    for path in entries_dir.glob("*.json"):
        try:
            entry = json.loads(path.read_text())
            endpoint = entry["endpoint"]
            item = LocalEndpoint(
                socket_path=endpoint["path"],
                token=entry["connectionToken"],
                pid=entry["pid"],
                protocol_version=entry.get("protocolVersion", ""),
            )
            mtime = path.stat().st_mtime
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if (
            entry.get("schemaVersion") != 2
            or endpoint.get("type") != "socket"
            or not all(isinstance(v, str) for v in (item.socket_path, item.token))
            or not isinstance(item.pid, int)
            or item.pid <= 0
        ):
            continue
        if _pid_alive(item.pid) and Path(item.socket_path).exists():
            found.append((mtime, item))
    found.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in found]


class AhpError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"AHP error {code}: {message}")
        self.code = code
        self.data = data


NotificationHandler = Callable[[str, dict], None]


class AhpConnection:
    """JSON-RPC requests, action dispatch, and notifications on one AHP connection."""

    def __init__(self, on_notification: NotificationHandler, client_id: str) -> None:
        self._on_notification = on_notification
        self.client_id = client_id
        self._ws: ClientConnection | None = None
        self._reader: asyncio.Task | None = None
        self._ids = itertools.count(1)
        self._client_seq = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self.closed = asyncio.Event()

    async def connect(self, endpoint: LocalEndpoint) -> dict:
        self._ws = await unix_connect(
            endpoint.socket_path,
            uri=f"ws://localhost/?tkn={quote(endpoint.token)}",
            max_size=MAX_MESSAGE_SIZE,
        )
        self._reader = asyncio.create_task(self._read_loop())
        return await self.request(
            "initialize",
            {
                "channel": ROOT_CHANNEL,
                "protocolVersions": PROTOCOL_VERSIONS,
                "clientId": self.client_id,
                "clientInfo": {"name": "vii", "version": "0.1"},
                "initialSubscriptions": [ROOT_CHANNEL],
            },
        )

    async def request(self, method: str, params: dict) -> Any:
        request_id = next(self._ids)
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
            )
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def dispatch(self, channel: str, action: dict) -> int:
        seq = next(self._client_seq)
        await self.notify(
            "dispatchAction",
            {
                "channel": channel,
                "action": action,
                "clientId": self.client_id,
                "clientSeq": seq,
            },
        )
        return seq

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()
        if self._reader is not None:
            self._reader.cancel()
            try:
                await self._reader
            except asyncio.CancelledError:
                pass
            self._reader = None
        self._fail_pending(ConnectionError("AHP connection closed"))
        self.closed.set()

    async def _send(self, payload: dict) -> None:
        if self._ws is None:
            raise ConnectionError("AHP connection is not open")
        await self._ws.send(json.dumps(payload))

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                await self._handle_message(msg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("AHP read loop ended: %s", exc)
        finally:
            self._fail_pending(ConnectionError("AHP connection closed"))
            self.closed.set()

    async def _handle_message(self, msg: dict) -> None:
        if "method" in msg and "id" in msg:
            # Host-initiated request (e.g. keep-alive ping).
            if msg["method"] == "ping":
                await self._send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            else:
                await self._send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "error": {
                            "code": METHOD_NOT_FOUND,
                            "message": f"Method not found: {msg['method']}",
                        },
                    }
                )
            return

        if "id" in msg:
            future = self._pending.get(msg["id"])
            if future is None or future.done():
                return
            if "error" in msg:
                err = msg["error"]
                future.set_exception(
                    AhpError(
                        err.get("code", 0), err.get("message", ""), err.get("data")
                    )
                )
            else:
                future.set_result(msg.get("result"))
            return

        method = msg.get("method")
        if method:
            self._on_notification(method, msg.get("params") or {})

    def _fail_pending(self, error: Exception) -> None:
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

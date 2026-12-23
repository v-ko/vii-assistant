"""Effect RPC WebSocket client and local server discovery for T3 Code."""

from __future__ import annotations

import asyncio
import ctypes
import datetime
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import websockets
from websockets.asyncio.client import ClientConnection

from assistant.paths import resolve_config_dir

log = logging.getLogger(__name__)

ORCHESTRATION_PROTOCOL_VERSION = "2"
MAX_MESSAGE_SIZE = 64 * 1024 * 1024
TOKEN_SCOPES = ("orchestration:read", "orchestration:operate")


def default_t3_home() -> Path:
    return Path(os.environ.get("T3CODE_HOME") or Path.home() / ".t3")


def default_token_cache_path() -> Path:
    return resolve_config_dir() / "t3-session.json"


def default_t3_cli_path() -> str | None:
    found = shutil.which("t3")
    if found:
        return found
    names = ("t3.cmd", "t3.exe", "t3") if os.name == "nt" else ("t3",)
    for base in (Path.home() / ".local" / "bin", Path.home() / ".t3" / "bin"):
        for name in names:
            candidate = base / name
            if candidate.is_file() and (
                os.name == "nt" or os.access(candidate, os.X_OK)
            ):
                return str(candidate)
    return None


@dataclass(frozen=True)
class T3ServerEndpoint:
    origin: str
    ws_origin: str
    pid: int
    server_version: str


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return kernel32.GetLastError() == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True
    return True


def _is_wsl_unc_path(path: Path) -> bool:
    raw = str(path).replace("/", "\\").lower()
    return raw.startswith("\\\\wsl$\\") or raw.startswith("\\\\wsl.localhost\\")


def find_local_t3_server(t3_home: Path | None = None) -> T3ServerEndpoint | None:
    """Return the running T3 Code server endpoint (explicit URL or server-runtime.json)."""
    explicit_origin = os.environ.get("VII_T3_SERVER_URL", "").strip()
    if explicit_origin and t3_home is None:
        origin = explicit_origin.rstrip("/")
        ws_origin = origin.replace("https://", "wss://", 1).replace(
            "http://", "ws://", 1
        )
        return T3ServerEndpoint(
            origin=origin,
            ws_origin=ws_origin,
            pid=0,
            server_version="",
        )
    home = t3_home or default_t3_home()
    runtime_path = home / "userdata" / "server-runtime.json"
    if not runtime_path.is_file():
        return None
    try:
        data = json.loads(runtime_path.read_text(encoding="utf-8"))
        pid = data["pid"]
        origin = data["origin"]
        version = str(data.get("serverVersion", ""))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if (
        not isinstance(pid, int)
        or pid <= 0
        or not isinstance(origin, str)
        or not origin
    ):
        return None
    # On Windows pointing at a WSL T3CODE_HOME (\\wsl$\...), server-runtime.json holds
    # a Linux PID that cannot be probed via Win32 OpenProcess.
    if not (_is_wsl_unc_path(home)) and not _pid_alive(pid):
        return None
    ws_origin = origin.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    return T3ServerEndpoint(
        origin=origin.rstrip("/"),
        ws_origin=ws_origin.rstrip("/"),
        pid=pid,
        server_version=version,
    )


class T3RpcError(Exception):
    def __init__(self, message: str, cause: Any = None) -> None:
        super().__init__(message)
        self.cause = cause


class T3TokenProvider:
    """Obtains and caches a least-privilege bearer token via `t3 auth session issue`."""

    def __init__(
        self,
        *,
        token: str | None = None,
        cache_path: Path | None = None,
        t3_cli: str | None = None,
        t3_home: Path | None = None,
    ) -> None:
        self._explicit_token = token
        self._cache_path = cache_path or default_token_cache_path()
        self._t3_cli = t3_cli
        self._t3_home = t3_home

    @property
    def can_refresh(self) -> bool:
        """Return False when using a fixed explicit or environment token."""
        return not (self._explicit_token or os.environ.get("VII_T3_TOKEN"))

    def get_token(self, origin: str, *, force_refresh: bool = False) -> str:
        if self._explicit_token:
            return self._explicit_token
        env_token = os.environ.get("VII_T3_TOKEN")
        if env_token:
            return env_token
        if not force_refresh:
            cached = self._load_cached(origin)
            if cached:
                return cached
        return self._issue_and_cache(origin)

    def _load_cached(self, origin: str) -> str | None:
        if not self._cache_path.is_file():
            return None
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        token = data.get("token")
        if data.get("origin") != origin or not isinstance(token, str) or not token:
            return None
        expires_at = data.get("expiresAt")
        if expires_at is not None:
            if not isinstance(expires_at, str) or not expires_at:
                return None
            try:
                exp = datetime.datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            except ValueError:
                return None
            if exp.tzinfo is None:
                return None
            if exp <= datetime.datetime.now(datetime.UTC) + datetime.timedelta(
                minutes=5
            ):
                return None
        return token

    def _issue_and_cache(self, origin: str) -> str:
        cli = self._t3_cli or default_t3_cli_path()
        if not cli:
            raise RuntimeError("t3 CLI not found; set VII_T3_TOKEN or install t3")
        cmd = [cli, "auth", "session", "issue"]
        if self._t3_home is not None:
            cmd.extend(["--base-dir", str(self._t3_home)])
        for scope in TOKEN_SCOPES:
            cmd.extend(["--scope", scope])
        cmd.extend(["--ttl", "30d", "--label", "vii-assistant", "--json"])
        run_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "text": True,
            "timeout": 15,
        }
        if sys.platform == "win32":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        raw = subprocess.check_output(cmd, **run_kwargs)
        issued = json.loads(raw)
        token = issued["token"]
        payload = {
            "origin": origin,
            "sessionId": issued.get("sessionId"),
            "token": token,
            "expiresAt": issued.get("expiresAt"),
        }
        self._write_cache_atomic(payload)
        return token

    def _write_cache_atomic(self, payload: dict[str, Any]) -> None:
        tmp_path: str | None = None
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=self._cache_path.parent,
                prefix=".t3-session.",
                suffix=".tmp",
            )
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(fd, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            os.replace(tmp_path, self._cache_path)
            tmp_path = None
        except OSError as exc:
            log.warning(
                "failed to cache T3 bearer token at %s: %s", self._cache_path, exc
            )
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


StreamCallback = Callable[[Any], Awaitable[None] | None]
StreamExitCallback = Callable[[Exception | None], Awaitable[None] | None]


@dataclass
class _StreamState:
    request_id: str
    on_value: StreamCallback
    on_exit: StreamExitCallback | None = None


class T3Connection:
    """Effect RPC client over T3 Code's authenticated `/ws` WebSocket transport."""

    def __init__(self, token_provider: T3TokenProvider | None = None) -> None:
        self._tokens = token_provider or T3TokenProvider()
        self._ws: ClientConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._ids = itertools.count(1)
        self._unary: dict[str, asyncio.Future[Any]] = {}
        self._streams: dict[str, _StreamState] = {}
        self.closed = asyncio.Event()

    async def connect(self, endpoint: T3ServerEndpoint) -> None:
        ticket = await self._mint_ws_ticket(endpoint.origin)
        url = (
            f"{endpoint.ws_origin}/ws"
            f"?wsTicket={quote(ticket, safe='')}"
            f"&orchestrationProtocol={ORCHESTRATION_PROTOCOL_VERSION}"
        )
        self._ws = await websockets.connect(
            url,
            additional_headers={
                "x-t3-orchestration-protocol": ORCHESTRATION_PROTOCOL_VERSION
            },
            max_size=MAX_MESSAGE_SIZE,
        )
        self.closed.clear()
        self._reader = asyncio.create_task(self._read_loop())

    async def _mint_ws_ticket(self, origin: str) -> str:
        token = await asyncio.to_thread(
            self._tokens.get_token, origin, force_refresh=False
        )
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{origin}/api/auth/websocket-ticket",
                headers={
                    "Authorization": f"Bearer {token}",
                    "x-t3-orchestration-protocol": ORCHESTRATION_PROTOCOL_VERSION,
                },
            )
            if resp.status_code == 401 and getattr(self._tokens, "can_refresh", True):
                refreshed = await asyncio.to_thread(
                    self._tokens.get_token, origin, force_refresh=True
                )
                if refreshed != token:
                    resp = await client.post(
                        f"{origin}/api/auth/websocket-ticket",
                        headers={
                            "Authorization": f"Bearer {refreshed}",
                            "x-t3-orchestration-protocol": ORCHESTRATION_PROTOCOL_VERSION,
                        },
                    )
            resp.raise_for_status()
            data = resp.json()
        ticket = data.get("ticket")
        if not isinstance(ticket, str) or not ticket:
            raise T3RpcError("T3 websocket-ticket response missing 'ticket'")
        return ticket

    async def request(self, tag: str, payload: dict[str, Any]) -> Any:
        req_id = str(next(self._ids))
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._unary[req_id] = future
        try:
            await self._send(
                {
                    "_tag": "Request",
                    "id": req_id,
                    "tag": tag,
                    "payload": payload,
                    "headers": [],
                }
            )
            return await future
        finally:
            self._unary.pop(req_id, None)

    async def subscribe(
        self,
        tag: str,
        payload: dict[str, Any],
        on_value: StreamCallback,
        *,
        on_exit: StreamExitCallback | None = None,
    ) -> str:
        req_id = str(next(self._ids))
        self._streams[req_id] = _StreamState(
            request_id=req_id, on_value=on_value, on_exit=on_exit
        )
        try:
            await self._send(
                {
                    "_tag": "Request",
                    "id": req_id,
                    "tag": tag,
                    "payload": payload,
                    "headers": [],
                }
            )
        except BaseException:
            self._streams.pop(req_id, None)
            if self._ws is not None and not self.closed.is_set():
                asyncio.create_task(self._best_effort_interrupt(req_id))
            raise
        return req_id

    async def _best_effort_interrupt(self, request_id: str) -> None:
        if self._ws is None or self.closed.is_set():
            return
        try:
            await self._send({"_tag": "Interrupt", "requestId": request_id})
        except Exception:  # noqa: BLE001
            pass

    async def unsubscribe(self, request_id: str) -> None:
        self._streams.pop(request_id, None)
        if self._ws is not None:
            try:
                await self._send({"_tag": "Interrupt", "requestId": request_id})
            except Exception:  # noqa: BLE001
                pass

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
        reader, self._reader = self._reader, None
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
            try:
                await reader
            except asyncio.CancelledError:
                pass
        await self._fail_all(ConnectionError("T3 connection closed"))
        self.closed.set()

    async def _send(self, frame: dict[str, Any]) -> None:
        if self._ws is None:
            raise ConnectionError("T3 connection is not open")
        await self._ws.send(json.dumps(frame))

    async def _read_loop(self) -> None:
        assert self._ws is not None
        close_error: Exception = ConnectionError("T3 connection closed")
        try:
            async for raw in self._ws:
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                defect = await self._handle_frame(msg)
                if defect is not None:
                    close_error = defect
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.debug("T3 read loop ended: %s", exc)
            close_error = ConnectionError(f"T3 connection closed: {exc}")
        finally:
            ws, self._ws = self._ws, None
            if ws is not None:
                try:
                    await ws.close()
                except Exception:  # noqa: BLE001
                    pass
            await self._fail_all(close_error)
            self.closed.set()

    async def _handle_frame(self, msg: dict[str, Any]) -> Exception | None:
        tag = msg.get("_tag")
        if tag == "Ping":
            await self._send({"_tag": "Pong"})
            return None

        if tag == "Defect":
            defect = msg.get("defect")
            return T3RpcError(f"T3 RPC connection defect: {defect}", cause=defect)

        req_id = msg.get("requestId")
        if req_id is None:
            return None
        req_key = str(req_id)

        if tag == "Chunk":
            stream = self._streams.get(req_key)
            if stream is None:
                return None
            for value in msg.get("values") or []:
                result = stream.on_value(value)
                if asyncio.iscoroutine(result):
                    await result
            # Acknowledge chunk for Effect RPC stream backpressure.
            if req_key in self._streams and self._ws is not None:
                await self._send({"_tag": "Ack", "requestId": req_key})
            return None

        if tag == "Exit":
            exit_data = msg.get("exit") or {}
            exit_tag = exit_data.get("_tag")
            future = self._unary.pop(req_key, None)
            if future is not None and not future.done():
                if exit_tag == "Success":
                    future.set_result(exit_data.get("value"))
                else:
                    cause = exit_data.get("cause")
                    future.set_exception(
                        T3RpcError(f"T3 RPC {req_key} failed: {cause}", cause=cause)
                    )
                return None

            stream = self._streams.pop(req_key, None)
            if stream is not None and stream.on_exit is not None:
                err: Exception | None = None
                if exit_tag != "Success":
                    cause = exit_data.get("cause")
                    err = T3RpcError(
                        f"T3 stream {req_key} failed: {cause}", cause=cause
                    )
                await self._notify_exit(stream.on_exit, err)
        return None

    async def _fail_all(self, error: Exception) -> None:
        for future in self._unary.values():
            if not future.done():
                future.set_exception(error)
        self._unary.clear()
        streams = list(self._streams.values())
        self._streams.clear()
        for stream in streams:
            if stream.on_exit is not None:
                await self._notify_exit(stream.on_exit, error)

    @staticmethod
    async def _notify_exit(
        callback: StreamExitCallback, error: Exception | None
    ) -> None:
        try:
            res = callback(error)
            if asyncio.iscoroutine(res):
                await res
        except Exception:  # noqa: BLE001
            log.exception("T3 stream exit callback raised")

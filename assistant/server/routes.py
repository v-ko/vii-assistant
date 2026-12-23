import asyncio
import hmac
import json
import mimetypes
import uuid
from typing import Any

import sivkit
from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sivkit.storage.blob_store import UnsafePath

import assistant.actions.app as app_actions
import assistant.actions.phone as phone_actions
import assistant.actions.terminal as terminal_actions
import assistant.procedures.recording as recording
import assistant.procedures.snippet as snippet
from assistant.facade import vii
from assistant.server.mcp_server import (
    SUPPORTED_MCP_PROTOCOL_VERSIONS,
    handle_mcp_rpc,
)
from assistant.services.fcm_push import FcmPushError
from assistant.web.page_token import DESKTOP_CHAT_TOKEN, PAGE_TOKEN

# Create the FastAPI app
router = APIRouter()


class CommandResponse(BaseModel):
    """Model for command responses."""

    success: bool
    message: str


def require_page_token(authorization: str = Header(default="")) -> None:
    if not hmac.compare_digest(authorization.encode(), f"Bearer {PAGE_TOKEN}".encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok", "service": "screenshot-assistant", "version": "0.1.0"}


class ApplyUpdateBody(BaseModel):
    allow_dirty: bool = False


@router.get("/update/status")
async def update_status(refresh: bool = False) -> dict[str, Any]:
    """Return current sivkit.updater status for this Vii desktop instance."""
    updater = getattr(vii, "_updater", None)
    if updater is None:
        return {
            "app": "vii-assistant",
            "state": "disabled",
            "message": "Updater disabled",
            "can_apply": False,
            "updating": False,
        }
    if refresh:
        st = await updater.async_check_now(refresh=True)
        return st.to_dict()
    return updater.status.to_dict()


@router.post("/update/apply")
async def update_apply(body: ApplyUpdateBody | None = None) -> dict[str, Any]:
    """Trigger out-of-process update apply via the configured update manifest."""
    updater = getattr(vii, "_updater", None)
    if updater is None:
        raise HTTPException(status_code=503, detail="Updater is disabled.")
    allow_dirty = bool(body.allow_dirty) if body is not None else False
    result = await updater.async_apply_update(allow_dirty=allow_dirty)
    if not result.get("ok"):
        status_code = int(result.get("status_code") or 409)
        if status_code < 400 or status_code >= 600:
            status_code = 409
        raise HTTPException(
            status_code=status_code,
            detail=str(result.get("error") or "Update could not be applied."),
        )
    return result


@router.post("/mcp")
@router.post("/mcp/")
async def mcp_post(request: Request) -> Response:
    """Streamable HTTP MCP endpoint for local coding agents (loopback-only)."""
    if request.headers.get("origin"):
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32000,
                    "message": "Cross-origin MCP requests forbidden",
                },
            },
            status_code=403,
        )
    proto_hdr = request.headers.get("mcp-protocol-version")
    if proto_hdr and proto_hdr.strip() not in SUPPORTED_MCP_PROTOCOL_VERSIONS:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": f"Unsupported MCP-Protocol-Version: {proto_hdr}",
                },
            },
            status_code=400,
        )
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: invalid JSON"},
            },
            status_code=400,
        )
    if vii._voice_replies is None:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": body.get("id") if isinstance(body, dict) else None,
                "error": {
                    "code": -32603,
                    "message": "Voice reply service not initialized",
                },
            },
            status_code=503,
        )
    result = await handle_mcp_rpc(
        body, vii.voice_replies, screen_share=vii._screen_share
    )
    if result is None:
        return Response(status_code=202)
    return JSONResponse(result)


@router.get("/mcp")
@router.get("/mcp/")
async def mcp_get() -> Response:
    return Response(status_code=405)


@router.delete("/mcp")
@router.delete("/mcp/")
async def mcp_delete() -> Response:
    return Response(status_code=200)


@router.post(
    "/toggle_terminal",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def toggle_terminal() -> CommandResponse:
    """Toggle the terminal window."""

    sivkit.call_delayed(terminal_actions.toggle_terminal, 0)
    return CommandResponse(success=True, message="Terminal toggled")


class OpenSessionRequest(BaseModel):
    session_id: str


def _normalize_open_session_id(raw_sid: str) -> str:
    prefix, sep, _rest = raw_sid.partition(":")
    if sep and prefix:
        svc = vii._agent_sessions
        known_backends = (
            set(svc._backends.keys())
            if svc is not None and svc._backends
            else {"t3", "ahp"}
        )
        if prefix in known_backends:
            return raw_sid
    return f"t3:{raw_sid}"


@router.post(
    "/sessions/open",
    dependencies=[Depends(require_page_token)],
)
async def open_session(body: OpenSessionRequest) -> dict[str, Any]:
    """Select an agent session in Vii and surface the chat window or drop-down terminal."""
    raw_sid = (body.session_id or "").strip()
    if not raw_sid:
        raise HTTPException(status_code=400, detail="session_id is required")
    session_id = _normalize_open_session_id(raw_sid)

    app = vii._app
    chat_state = getattr(app, "chat_state", None)
    terminal_state = getattr(app, "terminal_state", None)
    if chat_state is None:
        raise HTTPException(
            status_code=503, detail="Desktop chat UI is not available in this mode"
        )

    from assistant.components.chat_window.actions import open_chat_session

    found = (
        vii._agent_sessions is not None
        and vii._agent_sessions.store.find_one(id=session_id) is not None
    )
    if vii._agent_sessions is not None and not found:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Session {session_id} was not found in Vii "
                "(it may be archived or Vii may still be connecting to T3)."
            ),
        )
    popped_out = bool(chat_state.poppedOut)
    sivkit.call_delayed(
        open_chat_session, 0, args=[terminal_state, chat_state, session_id]
    )
    return {
        "ok": True,
        "session_id": session_id,
        "found": found,
        "popped_out": popped_out,
    }


@router.get(
    "/sessions/state",
    dependencies=[Depends(require_page_token)],
)
async def get_sessions_state() -> dict[str, Any]:
    """Read-only snapshot of Vii's currently selected desktop chat session."""
    if vii._desktop_chat_hub is not None:
        return vii._desktop_chat_hub.current_state_payload()
    app = vii._app
    chat_state = getattr(app, "chat_state", None)
    if chat_state is None:
        raise HTTPException(
            status_code=503, detail="Desktop chat UI is not available in this mode"
        )
    return {
        "selected_session_id": chat_state.selectedSessionId or None,
        "popped_out": bool(chat_state.poppedOut),
    }


@router.post(
    "/stop",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def stop_assistant() -> CommandResponse:
    """Interrupt assistant execution."""
    sivkit.call_delayed(app_actions.stop_assistant, 0)
    return CommandResponse(success=True, message="Assistant stopped")


@router.post(
    "/toggle_recording",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def toggle_recording() -> CommandResponse:
    """Toggle audio recording for transcription."""
    sivkit.call_delayed(recording.toggle_recording, 0)
    return CommandResponse(success=True, message="Recording toggled")


@router.post(
    "/snippet",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def take_snippet() -> CommandResponse:
    """Activate screen snippet overlay for region selection."""
    sivkit.call_delayed(snippet.start_snippet, 0)
    return CommandResponse(success=True, message="Snippet overlay activated")


# ── Supervised mode routes ───────────────────────────────────────


@router.post(
    "/supervised/correct",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def supervised_correct() -> CommandResponse:
    """Supervisor marks current turn as correct."""
    gate = vii.project_manager.hybrid_segment_service.supervised_gate
    sivkit.call_delayed(gate.submit_correct, 0)
    return CommandResponse(success=True, message="Marked correct")


@router.post(
    "/supervised/pass",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def supervised_pass() -> CommandResponse:
    """Supervisor passes (no label)."""
    gate = vii.project_manager.hybrid_segment_service.supervised_gate
    sivkit.call_delayed(gate.submit_pass, 0)
    return CommandResponse(success=True, message="Marked pass")


class SupervisedErrorRequest(BaseModel):
    correction: str


@router.post(
    "/supervised/error",
    response_model=CommandResponse,
    dependencies=[Depends(require_page_token)],
)
def supervised_error(body: SupervisedErrorRequest) -> CommandResponse:
    """Supervisor marks turn as error with correction text."""
    gate = vii.project_manager.hybrid_segment_service.supervised_gate
    sivkit.call_delayed(gate.submit_error, 0, args=[body.correction])
    return CommandResponse(success=True, message="Marked error")


# ── Phone page routes ────────────────────────────────────────────────


class PairingTextRequest(BaseModel):
    text: str


# The page's TrustedDevice from sivkit.
class PhoneDevice(BaseModel):
    publicKey: str
    name: str
    pairedAt: str
    lastSeen: str | None = None


@router.post("/phone/pairing_text", dependencies=[Depends(require_page_token)])
def phone_pairing_text(body: PairingTextRequest) -> CommandResponse:
    sivkit.call_delayed(phone_actions.set_pairing_text, 0, args=[body.text])
    return CommandResponse(success=True, message="Pairing text shown")


@router.post("/phone/pairing_expired", dependencies=[Depends(require_page_token)])
def phone_pairing_expired() -> CommandResponse:
    sivkit.call_delayed(phone_actions.end_pairing, 0)
    return CommandResponse(success=True, message="Pairing ended")


@router.post("/phone/device", dependencies=[Depends(require_page_token)])
def phone_device(body: PhoneDevice) -> CommandResponse:
    sivkit.call_delayed(
        phone_actions.save_phone_device, 0, args=[body.model_dump(exclude_none=True)]
    )
    return CommandResponse(success=True, message="Phone saved")


@router.post("/phone/password_changed", dependencies=[Depends(require_page_token)])
def phone_password_changed() -> CommandResponse:
    sivkit.call_delayed(phone_actions.password_changed, 0)
    return CommandResponse(success=True, message="Password saved")


class PhonePushRequest(BaseModel):
    type: str = "alert"
    title: str = "Vii"
    body: str = ""
    session_id: str = ""
    call_id: str = ""
    token: str | None = None


@router.get("/phone/push/status", dependencies=[Depends(require_page_token)])
def phone_push_status() -> dict[str, Any]:
    return vii.fcm_push.get_status()


@router.post("/phone/push", dependencies=[Depends(require_page_token)])
async def phone_push(body: PhonePushRequest) -> dict[str, Any]:
    try:
        result = await vii.fcm_push.send_push(
            push_type=body.type,
            title=body.title,
            body=body.body,
            session_id=body.session_id,
            call_id=body.call_id,
            token=body.token,
        )
    except FcmPushError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {"success": True, **result}


WS_AUTH_SUBPROTOCOL = "vii-token"
WS_FORBIDDEN_WRITE_CLOSE_CODE = 4403


class _ReadOnlySyncWebSocket:
    """Proxy around a FastAPI WebSocket that blocks client-originated store deltas.

    Roster and per-session trajectory stores are one-way authority mirrors; all
    client mutations must go through `/ws/agent-rpc` so paired clients cannot
    tamper with session capabilities, permissions, or shared trajectories.
    """

    def __init__(self, websocket: WebSocket) -> None:
        self._ws = websocket

    async def accept(self, subprotocol: str | None = None) -> None:
        await self._ws.accept(subprotocol=subprotocol)

    async def send_json(self, data: Any) -> None:
        await self._ws.send_json(data)

    async def receive_json(self) -> Any:
        msg = await self._ws.receive_json()
        if isinstance(msg, dict) and msg.get("type") == "delta":
            await self._ws.close(
                code=WS_FORBIDDEN_WRITE_CLOSE_CODE,
                reason="Read-only sync endpoint; use /ws/agent-rpc for commands",
            )
            raise WebSocketDisconnect(code=WS_FORBIDDEN_WRITE_CLOSE_CODE)
        return msg

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        await self._ws.close(code=code, reason=reason)


async def _authenticate_ws(websocket: WebSocket) -> bool:
    subprotocols = websocket.scope.get("subprotocols") or []
    token = (
        subprotocols[1]
        if len(subprotocols) >= 2 and subprotocols[0] == WS_AUTH_SUBPROTOCOL
        else ""
    )
    if not hmac.compare_digest(token.encode(), PAGE_TOKEN.encode()):
        await websocket.close(code=4401, reason="Unauthorized")
        return False
    return True


@router.websocket("/ws/chat-state")
async def chat_state_ws(websocket: WebSocket) -> None:
    """Read-only push stream of Vii's active desktop chat selection (`desktop.chat_state`)."""
    if not await _authenticate_ws(websocket):
        return
    await websocket.accept(subprotocol=WS_AUTH_SUBPROTOCOL)
    hub = vii._desktop_chat_hub
    if hub is None:
        app = vii._app
        chat_state = getattr(app, "chat_state", None)
        if chat_state is None:
            await websocket.close(code=4453, reason="Desktop chat UI unavailable")
            return
        await websocket.send_json(
            {
                "event": "desktop.chat_state",
                "params": {
                    "selected_session_id": chat_state.selectedSessionId or None,
                    "popped_out": bool(chat_state.poppedOut),
                },
            }
        )
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            return

    conn_id = uuid.uuid4().hex
    send_lock = asyncio.Lock()

    async def send_event(event: str, params: dict[str, Any]) -> None:
        async with send_lock:
            try:
                await websocket.send_json({"event": event, "params": params})
            except Exception:  # noqa: BLE001
                pass

    hub.register_state_observer(conn_id, send_event)
    try:
        await hub.send_initial_state(send_event)
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        hub.unregister_state_observer(conn_id)


@router.websocket("/ws/agent-sync")
async def agent_sync_ws(websocket: WebSocket) -> None:
    if not await _authenticate_ws(websocket):
        return
    await vii.agent_sync_endpoint.serve(
        _ReadOnlySyncWebSocket(websocket), subprotocol=WS_AUTH_SUBPROTOCOL  # type: ignore[arg-type]
    )


@router.websocket("/ws/chat-sync/{session_id:path}")
async def chat_sync_ws(websocket: WebSocket, session_id: str) -> None:
    if not await _authenticate_ws(websocket):
        return
    client = websocket.query_params.get("client", "desktop")
    max_chars = (
        vii.agent_sessions.phone_max_tool_result_chars if client == "phone" else None
    )
    try:
        async with vii.agent_sessions.open_session_endpoint(
            session_id, max_tool_result_chars=max_chars
        ) as endpoint:
            await endpoint.serve(
                _ReadOnlySyncWebSocket(websocket), subprotocol=WS_AUTH_SUBPROTOCOL  # type: ignore[arg-type]
            )
    except KeyError:
        await websocket.close(code=4404, reason="Session not found")


MAX_PENDING_RPC_TASKS = 32


@router.websocket("/ws/agent-rpc")
async def agent_rpc_ws(websocket: WebSocket) -> None:
    if not await _authenticate_ws(websocket):
        return
    await websocket.accept(subprotocol=WS_AUTH_SUBPROTOCOL)
    conn_id = uuid.uuid4().hex
    send_lock = asyncio.Lock()
    # Preserve per-connection FIFO order for session commands (e.g. send_prompt -> cancel_turn)
    # while allowing dictation.cancel to bypass an in-flight dictation.finish immediately.
    agent_order_lock = asyncio.Lock()
    pending_tasks: set[asyncio.Task[Any]] = set()

    async def send_json_safe(data: dict[str, Any]) -> None:
        async with send_lock:
            try:
                await websocket.send_json(data)
            except Exception:  # noqa: BLE001
                pass

    async def send_event(event: str, params: dict[str, Any]) -> None:
        await send_json_safe({"event": event, "params": params})

    desktop_token = websocket.query_params.get("desktop_token", "")
    is_desktop_client = bool(desktop_token) and hmac.compare_digest(
        desktop_token.encode(), DESKTOP_CHAT_TOKEN.encode()
    )

    if vii._screen_share is not None and is_desktop_client:
        vii._screen_share.register_desktop_sender(conn_id, send_event)
    if vii._desktop_chat_hub is not None and is_desktop_client:
        vii._desktop_chat_hub.register_sender(conn_id, send_event)
        await vii._desktop_chat_hub.send_initial_state(send_event)

    async def handle_one(payload: Any) -> None:
        method = payload.get("method") if isinstance(payload, dict) else None
        if isinstance(method, str) and method.startswith("desktop."):
            if not is_desktop_client:
                response = {
                    "id": payload.get("id"),
                    "error": {
                        "code": "forbidden",
                        "message": "Desktop RPCs require a desktop sessions client",
                    },
                }
            elif vii._desktop_chat_hub is None:
                response = {
                    "id": payload.get("id"),
                    "error": {
                        "code": "unavailable",
                        "message": "Desktop chat hub not initialized",
                    },
                }
            else:
                response = await vii._desktop_chat_hub.handle_rpc(
                    payload,
                    get_session_open_url=(
                        vii.agent_sessions.get_session_open_url
                        if vii._agent_sessions is not None
                        else None
                    ),
                )
        elif isinstance(method, str) and method.startswith("dictation."):
            response = await vii.phone_dictation.handle_rpc(
                payload, conn_id=conn_id, send_event=send_event
            )
        elif method == "phone.set_active_session" or (
            isinstance(method, str) and method.startswith("voice.")
        ):
            response = await vii.voice_replies.handle_rpc(payload, conn_id=conn_id)
        elif method == "phone.register_push_token":
            req_id = payload.get("id")
            params = (
                payload.get("params") if isinstance(payload.get("params"), dict) else {}
            )
            token = params.get("token")
            if not isinstance(token, str) or not token.strip():
                response = {
                    "id": req_id,
                    "error": {
                        "code": "invalid_params",
                        "message": "token must be a non-empty string",
                    },
                }
            else:
                phone_actions.save_phone_push_token(token.strip())
                response = {"id": req_id, "result": {"ok": True}}
        else:
            async with agent_order_lock:
                response = await vii.agent_sessions.handle_rpc(payload)
        await send_json_safe(response)

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                await send_json_safe(
                    {
                        "id": None,
                        "error": {
                            "code": "invalid_request",
                            "message": f"Invalid JSON: {exc}",
                        },
                    }
                )
                continue
            if len(pending_tasks) >= MAX_PENDING_RPC_TASKS:
                req_id = payload.get("id") if isinstance(payload, dict) else None
                await send_json_safe(
                    {
                        "id": req_id,
                        "error": {
                            "code": "overloaded",
                            "message": "Too many concurrent RPC requests",
                        },
                    }
                )
                continue
            task = asyncio.create_task(handle_one(payload))
            pending_tasks.add(task)
            task.add_done_callback(pending_tasks.discard)
    except WebSocketDisconnect:
        pass
    finally:
        for task in list(pending_tasks):
            if not task.done():
                task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        if vii._phone_dictation is not None:
            vii.phone_dictation.on_connection_closed(conn_id)
        if vii._voice_replies is not None:
            vii.voice_replies.on_connection_closed(conn_id)
        if vii._screen_share is not None and is_desktop_client:
            vii._screen_share.unregister_desktop_sender(conn_id)
        if vii._desktop_chat_hub is not None and is_desktop_client:
            vii._desktop_chat_hub.unregister_sender(conn_id)


@router.websocket("/ws/call-audio")
async def call_audio_ws(websocket: WebSocket) -> None:
    if not await _authenticate_ws(websocket):
        return
    await websocket.accept(subprotocol=WS_AUTH_SUBPROTOCOL)
    dictation = vii.phone_dictation
    stream_id = dictation.attach_audio_stream()
    try:
        while True:
            dictation.feed_audio(stream_id, await websocket.receive_bytes())
    except WebSocketDisconnect:
        pass
    finally:
        dictation.detach_audio_stream(stream_id)


MAX_BLOB_UPLOAD_BYTES = 10 * 1024 * 1024
BLOB_CHUNK_BYTES = 16 * 1024

_MIME_EXTENSIONS = {
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "image/gif": "gif",
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
}


def _infer_blob_extension(path: str, mime: str) -> str:
    base_mime = mime.split(";", 1)[0].strip().lower() if mime else ""
    if base_mime in _MIME_EXTENSIONS:
        return _MIME_EXTENSIONS[base_mime]
    guessed = mimetypes.guess_extension(base_mime) if base_mime else None
    if guessed:
        return guessed.lstrip(".")
    if "." in path:
        ext = path.rsplit(".", 1)[1].lower()
        if ext.isalnum() and len(ext) <= 8:
            return ext
    return "bin"


@router.websocket("/ws/blobs")
async def blobs_ws(websocket: WebSocket) -> None:
    """Chunked binary blob transfer backed by sivkit's content-addressed BlobStore."""
    if not await _authenticate_ws(websocket):
        return
    await websocket.accept(subprotocol=WS_AUTH_SUBPROTOCOL)
    blob_store = vii.chat_blobs
    put_state: dict[str, Any] | None = None

    try:
        while True:
            frame = await websocket.receive()
            if frame.get("type") == "websocket.disconnect":
                break
            raw_bytes = frame.get("bytes")
            if raw_bytes is not None:
                if put_state is None:
                    continue
                buf: bytearray = put_state["buf"]
                if len(buf) + len(raw_bytes) > MAX_BLOB_UPLOAD_BYTES:
                    req_id = put_state["id"]
                    put_state = None
                    await websocket.send_json(
                        {
                            "op": "error",
                            "id": req_id,
                            "message": f"Blob exceeds {MAX_BLOB_UPLOAD_BYTES} byte limit",
                        }
                    )
                    continue
                buf.extend(raw_bytes)
                continue

            raw_text = frame.get("text")
            if raw_text is None:
                continue
            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            op = msg.get("op")
            req_id = str(msg.get("id") or "")

            if op == "put":
                size = int(msg.get("size") or 0)
                if size < 0 or size > MAX_BLOB_UPLOAD_BYTES:
                    await websocket.send_json(
                        {
                            "op": "error",
                            "id": req_id,
                            "message": f"Blob size {size} exceeds limit",
                        }
                    )
                    continue
                put_state = {
                    "id": req_id,
                    "path": str(msg.get("path") or ""),
                    "mime": str(msg.get("mime") or "application/octet-stream"),
                    "buf": bytearray(),
                }
            elif op == "end":
                if put_state is None or put_state["id"] != req_id:
                    await websocket.send_json(
                        {"op": "error", "id": req_id, "message": "No active upload"}
                    )
                    continue
                data = bytes(put_state["buf"])
                ext = _infer_blob_extension(put_state["path"], put_state["mime"])
                put_state = None
                rel_path = await asyncio.to_thread(blob_store.add, data, ext)
                content_hash = blob_store.hash_for_data(data)
                await websocket.send_json(
                    {"op": "ok", "id": req_id, "hash": content_hash, "path": rel_path}
                )
            elif op == "get":
                rel_path = str(msg.get("path") or "")
                data: bytes | None = None
                mime = "application/octet-stream"
                if rel_path.startswith("t3:"):
                    backend = (
                        vii._agent_sessions._backends.get("t3")
                        if vii._agent_sessions is not None
                        else None
                    )
                    fetch_fn = getattr(backend, "fetch_attachment", None)
                    if fetch_fn is not None:
                        try:
                            data, mime = await fetch_fn(rel_path[3:])
                        except Exception as exc:  # noqa: BLE001
                            await websocket.send_json(
                                {"op": "error", "id": req_id, "message": str(exc)}
                            )
                            continue
                else:
                    try:
                        abs_path = blob_store.get_path(rel_path)
                    except UnsafePath:
                        await websocket.send_json(
                            {
                                "op": "error",
                                "id": req_id,
                                "message": "Invalid blob path",
                            }
                        )
                        continue
                    if abs_path is not None:
                        data = await asyncio.to_thread(abs_path.read_bytes)
                        mime = (
                            mimetypes.guess_type(abs_path.name)[0]
                            or "application/octet-stream"
                        )
                if data is None:
                    await websocket.send_json(
                        {
                            "op": "error",
                            "id": req_id,
                            "message": f"Blob not found: {rel_path}",
                        }
                    )
                    continue
                await websocket.send_json(
                    {"op": "meta", "id": req_id, "mime": mime, "size": len(data)}
                )
                for offset in range(0, len(data), BLOB_CHUNK_BYTES):
                    await websocket.send_bytes(data[offset : offset + BLOB_CHUNK_BYTES])
                await websocket.send_json({"op": "end", "id": req_id})
            elif op == "delete":
                rel_path = str(msg.get("path") or "")
                try:
                    await asyncio.to_thread(blob_store.remove, rel_path)
                except UnsafePath:
                    await websocket.send_json(
                        {"op": "error", "id": req_id, "message": "Invalid blob path"}
                    )
                    continue
                await websocket.send_json({"op": "ok", "id": req_id})
            else:
                await websocket.send_json(
                    {"op": "error", "id": req_id, "message": f"Unknown blob op: {op}"}
                )
    except WebSocketDisconnect:
        pass


@router.post("/agent/rpc", dependencies=[Depends(require_page_token)])
async def agent_rpc_http(body: dict[str, Any]) -> dict[str, Any]:
    return await vii.agent_sessions.handle_rpc(body)

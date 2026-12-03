"""VS Code Agent Host Protocol (AHP) implementation of AgentBackend."""

from __future__ import annotations

import asyncio
import datetime
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from sivkit.storage.base_store import Store

from assistant.agents.ahp_connection import (
    ROOT_CHANNEL,
    AhpConnection,
    AhpError,
    LocalEndpoint,
    find_local_endpoints,
)
from assistant.agents.backend import (
    CANCELLED,
    COMPLETE,
    ERROR,
    IDLE,
    INPUT_NEEDED,
    RUNNING,
    AgentEvents,
    BackendCapabilities,
    PermissionInfo,
    SessionInfo,
    Unsubscribe,
)

log = logging.getLogger(__name__)

# AHP SessionStatus bitmask values
STATUS_IDLE = 1
STATUS_ERROR = 2
STATUS_IN_PROGRESS = 8
STATUS_INPUT_NEEDED = 16
STATUS_ARCHIVED = 64

TURN_ENDS = {
    "chat/turnComplete": COMPLETE,
    "chat/turnCancelled": CANCELLED,
    "chat/error": ERROR,
}


def status_name(bits: int) -> str:
    if bits & STATUS_ERROR:
        return ERROR
    if bits & STATUS_INPUT_NEEDED:
        return INPUT_NEEDED
    if bits & STATUS_IN_PROGRESS:
        return RUNNING
    return IDLE


def _path_of(file_uri: str) -> str:
    parts = urlsplit(file_uri)
    return unquote(parts.path) if parts.scheme == "file" else file_uri


def session_info(summary: dict) -> SessionInfo:
    directories = summary.get("workingDirectories") or []
    return SessionInfo(
        external_id=summary["resource"],
        title=summary.get("title") or "New session",
        status=status_name(summary.get("status", STATUS_IDLE)),
        provider=summary.get("provider", ""),
        working_directory=_path_of(directories[0]) if directories else "",
        modified_at=summary.get("modifiedAt", ""),
    )


@dataclass
class _Turn:
    id: str
    started: float


class AhpBackend:
    name = "ahp"
    capabilities = BackendCapabilities(
        can_prompt=True,
        can_cancel=True,
        can_approve=True,
        has_history=False,
    )

    def __init__(
        self,
        events: AgentEvents,
        provider: str = "copilotcli",
        entries_dir: Path | None = None,
        retry_delay: float = 5.0,
    ) -> None:
        self._events = events
        self._provider = provider
        self._entries_dir = entries_dir
        self._retry_delay = retry_delay
        self._connection: AhpConnection | None = None
        self._summaries: dict[str, dict] = {}
        self._chat_sessions: dict[str, str] = {}
        self._session_chats: dict[str, str] = {}
        self._turns: dict[str, _Turn] = {}
        self._markdown_parts: set[str] = set()

    async def run(self) -> None:
        while True:
            endpoints = find_local_endpoints(self._entries_dir)
            if endpoints:
                try:
                    await self._serve(endpoints[0])
                except Exception as error:  # noqa: BLE001
                    log.info("agent host connection failed: %s", error)
            await asyncio.sleep(self._retry_delay)

    async def _serve(self, endpoint: LocalEndpoint) -> None:
        connection = AhpConnection(
            self._on_notification, client_id=f"vii-{uuid.uuid4()}"
        )
        self._chat_sessions.clear()
        self._session_chats.clear()
        self._turns.clear()
        self._markdown_parts.clear()
        try:
            await connection.connect(endpoint)
            self._connection = connection
            self._summaries = {}
            listed = {s["resource"]: s for s in await self._list_sessions()}
            # Notifications that arrived while listing are newer than the snapshot.
            self._summaries = {**listed, **self._summaries}
            self._events.connection_changed(True)
            self._events.sessions_listed(
                [session_info(s) for s in self._summaries.values()]
            )
            await connection.closed.wait()
        finally:
            await connection.close()
            if self._connection is connection:
                self._connection = None
                self._events.connection_changed(False)

    async def _list_sessions(self) -> list[dict]:
        sessions: list[dict] = []
        params: dict = {"channel": ROOT_CHANNEL}
        while True:
            page = await self._require_connection().request("listSessions", params)
            sessions += [
                s
                for s in page.get("items", [])
                if not s.get("status", 0) & STATUS_ARCHIVED
            ]
            if not page.get("nextCursor"):
                return sessions
            params = {"channel": ROOT_CHANNEL, "cursor": page["nextCursor"]}

    def _require_connection(self) -> AhpConnection:
        if self._connection is None:
            raise ConnectionError("vii is not connected to the VS Code agent host")
        return self._connection

    # --- commands --------------------------------------------------------

    async def create_session(
        self,
        working_directory: Path,
        *,
        model_selection: dict | None = None,
    ) -> str:
        _ = model_selection
        connection = self._require_connection()
        uri = f"ahp-session:/{uuid.uuid4()}"
        directory = working_directory.resolve().as_uri()
        await connection.request(
            "createSession",
            {
                "channel": uri,
                "provider": self._provider,
                "workingDirectories": [directory],
                "config": {"isolation": "folder"},
            },
        )
        result = await connection.request("subscribe", {"channel": uri})
        state = result["snapshot"]["state"]
        summary = {
            "resource": uri,
            "provider": self._provider,
            "title": state.get("title", ""),
            "status": STATUS_IDLE,
            "workingDirectories": [directory],
            "modifiedAt": datetime.datetime.now(datetime.UTC).isoformat(),
            "defaultChat": state.get("defaultChat"),
        }
        self._summaries[uri] = summary
        self._events.session_changed(session_info(summary))
        return uri

    async def send_prompt(self, external_id: str, text: str) -> str:
        connection = self._require_connection()
        chat = await self._subscribe_chat(external_id)
        turn_id = str(uuid.uuid4())
        self._turns[external_id] = _Turn(turn_id, time.monotonic())
        await connection.dispatch(
            chat,
            {
                "type": "chat/turnStarted",
                "turnId": turn_id,
                "startedAt": datetime.datetime.now(datetime.UTC).isoformat(),
                "message": {"text": text, "origin": {"kind": "user"}},
            },
        )
        return turn_id

    async def cancel_turn(self, external_id: str, turn_id: str | None = None) -> None:
        chat = await self._subscribe_chat(external_id)
        turn = self._turns.get(external_id)
        if turn is None or turn_id not in (None, turn.id):
            return
        duration = int((time.monotonic() - turn.started) * 1000)
        await self._require_connection().dispatch(
            chat,
            {"type": "chat/turnCancelled", "turnId": turn.id, "duration": duration},
        )

    async def resolve_permission(
        self,
        external_id: str,
        request_id: str,
        approved: bool,
        note: str = "",
    ) -> None:
        chat = await self._subscribe_chat(external_id)
        action: dict = {
            "type": "chat/toolCallConfirmationResponse",
            "requestId": request_id,
            "approved": approved,
        }
        if note:
            action["reason"] = note
        await self._require_connection().dispatch(chat, action)
        self._events.permission_cleared(external_id, request_id)

    async def open_session_store(
        self,
        external_id: str,
        store: Store,
        *,
        max_tool_result_chars: int | None = None,
    ) -> Unsubscribe:
        raise NotImplementedError("AhpBackend does not support trajectory stores")

    def open_url(self, external_id: str) -> str:
        parts = urlsplit(external_id)
        url = f"vscode://agents/agent-host-session/{parts.scheme}/{parts.path.lstrip('/')}"
        if parts.netloc or parts.query or parts.fragment:
            url += f"?session={quote(external_id, safe='')}"
        return url

    async def _subscribe_chat(self, session: str) -> str:
        if session in self._session_chats:
            return self._session_chats[session]
        connection = self._require_connection()
        chat = (self._summaries.get(session) or {}).get("defaultChat")
        if not chat:
            result = await connection.request("subscribe", {"channel": session})
            chat = result["snapshot"]["state"].get("defaultChat")
        if not chat:
            raise AhpError(0, f"session {session} has no chat")
        result = await connection.request("subscribe", {"channel": chat})
        self._chat_sessions[chat] = session
        self._session_chats[session] = chat
        active = result["snapshot"]["state"].get("activeTurn")
        if active:
            self._turns[session] = _Turn(active["id"], time.monotonic())
        return chat

    # --- notifications ---------------------------------------------------

    def _on_notification(self, method: str, params: dict) -> None:
        if method == "action":
            self._on_action(params)
        elif method == "root/sessionAdded":
            summary = params["summary"]
            known = self._summaries.get(summary["resource"], {})
            self._summaries[summary["resource"]] = {**known, **summary}
            self._publish(summary["resource"])
        elif method == "root/sessionRemoved":
            session = params["session"]
            self._summaries.pop(session, None)
            self._events.session_removed(session)
        elif method == "root/sessionSummaryChanged":
            summary = self._summaries.get(params["session"])
            if summary is not None:
                summary.update(params["changes"])
                self._publish(params["session"])

    def _publish(self, session: str) -> None:
        summary = self._summaries[session]
        if summary.get("status", 0) & STATUS_ARCHIVED:
            self._events.session_removed(session)
        else:
            self._events.session_changed(session_info(summary))

    def _on_action(self, params: dict) -> None:
        channel = params.get("channel", "")
        action = params.get("action", {})
        kind = action.get("type", "")
        if params.get("rejectionReason"):
            log.warning("agent host rejected %s: %s", kind, params["rejectionReason"])
            session = self._chat_sessions.get(channel)
            if kind == "chat/turnStarted" and session is not None:
                turn = self._turns.get(session)
                if turn is not None and turn.id == action.get("turnId"):
                    del self._turns[session]
                self._events.turn_ended(session, action.get("turnId", ""), ERROR)
            return
        if kind == "session/chatUpdated" and channel in self._summaries:
            status = action.get("changes", {}).get("status")
            if status is not None and self._session_chats.get(channel) == action.get(
                "chat"
            ):
                self._set_status(channel, status)
            return
        session = self._chat_sessions.get(channel)
        if session is None:
            return
        turn_id = action.get("turnId", "")
        if kind == "chat/turnStarted":
            self._turns[session] = _Turn(turn_id, time.monotonic())
            self._set_status(session, STATUS_IN_PROGRESS)
            self._events.turn_started(session, turn_id)
        elif kind == "chat/responsePart":
            part = action.get("part", {})
            if part.get("kind") == "markdown":
                self._markdown_parts.add(part["id"])
                if part.get("content"):
                    self._events.reply_text(session, turn_id, part["content"])
        elif kind == "chat/delta":
            if action.get("partId") in self._markdown_parts and action.get("content"):
                self._events.reply_text(session, turn_id, action["content"])
        elif kind == "chat/toolCallConfirmation":
            request_id = action.get("requestId") or action.get("toolCallId", "")
            summary = (
                action.get("title")
                or action.get("message")
                or action.get("toolName")
                or "Permission requested"
            )
            if request_id:
                self._set_status(session, STATUS_INPUT_NEEDED)
                self._events.permission_requested(
                    PermissionInfo(
                        external_session_id=session,
                        request_id=request_id,
                        action_summary=summary,
                        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
                    )
                )
        elif kind == "chat/toolCallConfirmationResponse":
            request_id = action.get("requestId") or action.get("toolCallId", "")
            if request_id:
                self._events.permission_cleared(session, request_id)
        elif kind in TURN_ENDS:
            turn = self._turns.get(session)
            if turn is not None and turn.id == turn_id:
                del self._turns[session]
            self._set_status(
                session, STATUS_ERROR if kind == "chat/error" else STATUS_IDLE
            )
            self._events.turn_ended(session, turn_id, TURN_ENDS[kind])

    def _set_status(self, session: str, status: int) -> None:
        summary = self._summaries.get(session)
        if summary is None or summary.get("status") == status:
            return
        summary["status"] = status
        self._events.session_changed(session_info(summary))

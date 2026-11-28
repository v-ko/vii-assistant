"""Desktop hub owning the synced agent session store and dispatching phone commands."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

from sivkit.storage.delta import Delta
from sivkit.storage.in_memory_store import InMemoryStore
from sivkit.storage.origin import Origin

from assistant.actions.agents import (
    append_last_message,
    clear_backend_entities,
    clear_permission,
    permission_entity_id,
    remove_session,
    session_entity_id,
    set_last_message,
    sync_sessions,
    upsert_permission,
    upsert_session,
)
from assistant.agents.backend import AgentBackend, PermissionInfo, SessionInfo
from assistant.model.agent_control import (
    PHONE_COMMAND_ID,
    AgentSession,
    PermissionDecision,
    PermissionRequest,
    PhoneCommand,
)

log = logging.getLogger(__name__)


class AgentSessionService:
    """Owns the InMemoryStore synced to the phone and bridges it to an AgentBackend."""

    def __init__(self, store: InMemoryStore | None = None) -> None:
        self.store = store or InMemoryStore()
        self._backend: AgentBackend | None = None
        self._backend_task: asyncio.Task | None = None
        self._connected = False
        self._handled_command_seq = 0
        self._handled_decisions: set[str] = set()
        self._reply_turns: dict[str, str] = {}
        self._is_remote_origin: Callable[[Origin | None], bool] = lambda _o: False
        self.store.add_on_changes_callback(self._on_store_changes)

    def set_remote_origin_filter(
        self, predicate: Callable[[Origin | None], bool]
    ) -> None:
        """Identify which store-change origins come from connected phone clients."""
        self._is_remote_origin = predicate

    @property
    def connected(self) -> bool:
        return self._connected

    def set_backend(self, backend: AgentBackend) -> None:
        self._backend = backend

    def start(self) -> None:
        if self._backend is None or self._backend_task is not None:
            return
        self._backend_task = asyncio.ensure_future(self._backend.run())

    async def stop(self) -> None:
        if self._backend_task is not None:
            self._backend_task.cancel()
            try:
                await self._backend_task
            except asyncio.CancelledError:
                pass
            self._backend_task = None

    # --- AgentEvents callbacks -------------------------------------------

    def connection_changed(self, connected: bool) -> None:
        self._connected = connected
        if not connected:
            clear_backend_entities(self.store)

    def sessions_listed(self, sessions: list[SessionInfo]) -> None:
        sync_sessions(self.store, self._backend_name(), sessions)

    def session_changed(self, session: SessionInfo) -> None:
        upsert_session(self.store, self._backend_name(), session)

    def session_removed(self, external_id: str) -> None:
        remove_session(self.store, self._backend_name(), external_id)

    def turn_started(self, external_id: str, turn_id: str) -> None:
        sid = session_entity_id(self._backend_name(), external_id)
        self._reply_turns[sid] = turn_id
        set_last_message(self.store, sid, "")

    def reply_text(self, external_id: str, turn_id: str, text: str) -> None:
        sid = session_entity_id(self._backend_name(), external_id)
        if self._reply_turns.get(sid) != turn_id:
            self._reply_turns[sid] = turn_id
            set_last_message(self.store, sid, text)
        else:
            append_last_message(self.store, sid, text)

    def turn_ended(self, external_id: str, turn_id: str, how: str) -> None:
        log.debug("turn %s on %s ended (%s)", turn_id, external_id, how)

    def permission_requested(self, permission: PermissionInfo) -> None:
        upsert_permission(self.store, self._backend_name(), permission)

    def permission_cleared(self, external_session_id: str, request_id: str) -> None:
        clear_permission(
            self.store, self._backend_name(), external_session_id, request_id
        )

    # --- Direct commands -------------------------------------------------

    async def create_session(self, working_directory: Path) -> str:
        backend = self._require_backend()
        external_id = await backend.create_session(working_directory)
        return session_entity_id(backend.name, external_id)

    async def send_prompt(self, session_id: str, text: str) -> str:
        session = self._require_session(session_id)
        return await self._require_backend().send_prompt(session.external_id, text)

    async def cancel_turn(self, session_id: str) -> None:
        session = self._require_session(session_id)
        await self._require_backend().cancel_turn(session.external_id)

    async def resolve_permission(
        self, permission_id: str, approved: bool, note: str = ""
    ) -> None:
        req = self.store.find_one(id=permission_id)
        if not isinstance(req, PermissionRequest):
            return
        session = self._require_session(req.session_id)
        await self._require_backend().resolve_permission(
            session.external_id, req.request_id, approved, note
        )

    # --- Remote store change dispatch ------------------------------------

    def _on_store_changes(self, delta: Delta, origin: Origin | None) -> None:
        if not self._is_remote_origin(origin):
            return
        touched = delta.asdict()
        if PHONE_COMMAND_ID in touched:
            cmd = self.store.find_one(id=PHONE_COMMAND_ID)
            if isinstance(cmd, PhoneCommand) and cmd.seq > self._handled_command_seq:
                self._handled_command_seq = cmd.seq
                asyncio.ensure_future(self._dispatch_phone_command(cmd))

        for entity_id in touched:
            entity = self.store.find_one(id=entity_id)
            if (
                isinstance(entity, PermissionDecision)
                and entity.id not in self._handled_decisions
            ):
                self._handled_decisions.add(entity.id)
                asyncio.ensure_future(self._dispatch_permission_decision(entity))

    async def _dispatch_phone_command(self, cmd: PhoneCommand) -> None:
        try:
            if cmd.kind == "prompt" and cmd.text.strip():
                await self.send_prompt(cmd.session_id, cmd.text)
            elif cmd.kind == "cancel":
                await self.cancel_turn(cmd.session_id)
        except Exception:  # noqa: BLE001
            log.exception("failed to execute phone command %s", cmd.kind)

    async def _dispatch_permission_decision(self, decision: PermissionDecision) -> None:
        try:
            await self.resolve_permission(
                decision.permission_id,
                approved=decision.decision == "approve",
                note=decision.note,
            )
        except Exception:  # noqa: BLE001
            log.exception("failed to resolve permission %s", decision.permission_id)

    # --- Helpers ---------------------------------------------------------

    def _backend_name(self) -> str:
        return self._backend.name if self._backend else "unknown"

    def _require_backend(self) -> AgentBackend:
        if self._backend is None:
            raise RuntimeError("No agent backend configured")
        return self._backend

    def _require_session(self, session_id: str) -> AgentSession:
        entity = self.store.find_one(id=session_id)
        if not isinstance(entity, AgentSession):
            raise KeyError(f"Unknown agent session: {session_id}")
        return entity

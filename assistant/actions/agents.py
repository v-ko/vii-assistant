"""Service actions mutating the agent session store."""

from __future__ import annotations

import attrs
from sivkit.libs.action import action
from sivkit.storage.base_store import Store

from assistant.agents.backend import BackendCapabilities, PermissionInfo, SessionInfo
from assistant.model.agent_control import (
    AGENT_SETTINGS_ID,
    AgentSession,
    AgentSettings,
    PermissionRequest,
    VoiceReply,
)


def _validate_backend_name(backend: str) -> None:
    if not backend or ":" in backend:
        raise ValueError(
            f"Invalid backend name {backend!r}: must be non-empty without ':'"
        )


def session_entity_id(backend: str, external_id: str) -> str:
    _validate_backend_name(backend)
    return f"{backend}:{external_id}"


def permission_entity_id(session_id: str, request_id: str) -> str:
    return f"perm:{session_id}:{request_id}"


def _belongs_to_backend(session_id: str, backend: str) -> bool:
    _validate_backend_name(backend)
    return session_id.startswith(f"{backend}:")


def _upsert_session_entity(
    store: Store,
    session_id: str,
    backend: str,
    info: SessionInfo,
    capabilities: BackendCapabilities | None = None,
) -> None:
    existing = store.find_one(id=session_id)
    last_message = existing.last_message if isinstance(existing, AgentSession) else ""
    caps = info.capabilities or capabilities or BackendCapabilities()
    updated = AgentSession(
        id=session_id,
        backend=backend,
        external_id=info.external_id,
        title=info.title,
        status=info.status,
        provider=info.provider,
        working_directory=info.working_directory,
        modified_at=info.modified_at,
        last_message=last_message,
        can_prompt=caps.can_prompt,
        can_cancel=caps.can_cancel,
        can_approve=caps.can_approve,
        has_history=caps.has_history,
        pinned=info.pinned,
        settled=info.settled,
        snoozed=info.snoozed,
        unread=info.unread,
        is_subagent=info.is_subagent,
    )
    if existing is None:
        store.insert_one(updated)
    else:
        store.update_one(updated)


@action("agents.sync_sessions", issuer="service")
def sync_sessions(
    store: Store,
    backend: str,
    sessions: list[SessionInfo],
    capabilities: BackendCapabilities | None = None,
) -> None:
    seen: set[str] = set()
    for info in sessions:
        sid = session_entity_id(backend, info.external_id)
        seen.add(sid)
        _upsert_session_entity(store, sid, backend, info, capabilities)
    for existing in list(store.find()):
        if (
            isinstance(existing, AgentSession)
            and existing.backend == backend
            and existing.id not in seen
        ):
            store.remove_one(existing)
        elif (
            isinstance(existing, PermissionRequest)
            and _belongs_to_backend(existing.session_id, backend)
            and existing.session_id not in seen
        ):
            store.remove_one(existing)


@action("agents.upsert_session", issuer="service")
def upsert_session(
    store: Store,
    backend: str,
    session: SessionInfo,
    capabilities: BackendCapabilities | None = None,
) -> None:
    sid = session_entity_id(backend, session.external_id)
    _upsert_session_entity(store, sid, backend, session, capabilities)


@action("agents.remove_session", issuer="service")
def remove_session(store: Store, backend: str, external_id: str) -> None:
    sid = session_entity_id(backend, external_id)
    entity = store.find_one(id=sid)
    if entity is not None:
        store.remove_one(entity)
    for existing in list(store.find()):
        if isinstance(existing, PermissionRequest) and existing.session_id == sid:
            store.remove_one(existing)


@action("agents.set_last_message", issuer="service")
def set_last_message(store: Store, session_id: str, text: str) -> None:
    entity = store.find_one(id=session_id)
    if isinstance(entity, AgentSession):
        store.update_one(attrs.evolve(entity, last_message=text))


@action("agents.append_last_message", issuer="service")
def append_last_message(store: Store, session_id: str, text: str) -> None:
    entity = store.find_one(id=session_id)
    if isinstance(entity, AgentSession):
        store.update_one(attrs.evolve(entity, last_message=entity.last_message + text))


@action("agents.upsert_permission", issuer="service")
def upsert_permission(store: Store, backend: str, permission: PermissionInfo) -> None:
    sid = session_entity_id(backend, permission.external_session_id)
    pid = permission_entity_id(sid, permission.request_id)
    req = PermissionRequest(
        id=pid,
        session_id=sid,
        request_id=permission.request_id,
        action_summary=permission.action_summary,
        status="pending",
        created_at=permission.created_at,
    )
    if store.find_one(id=pid) is None:
        store.insert_one(req)
    else:
        store.update_one(req)


@action("agents.clear_permission", issuer="service")
def clear_permission(
    store: Store, backend: str, external_session_id: str, request_id: str
) -> None:
    sid = session_entity_id(backend, external_session_id)
    pid = permission_entity_id(sid, request_id)
    existing = store.find_one(id=pid)
    if isinstance(existing, PermissionRequest):
        store.remove_one(existing)


@action("agents.clear_backend_entities", issuer="service")
def clear_backend_entities(store: Store, backend: str) -> None:
    _validate_backend_name(backend)
    for entity in list(store.find()):
        if isinstance(entity, AgentSession) and entity.backend == backend:
            store.remove_one(entity)
        elif isinstance(entity, PermissionRequest) and _belongs_to_backend(
            entity.session_id, backend
        ):
            store.remove_one(entity)


@action("agents.upsert_agent_settings", issuer="service")
def upsert_agent_settings(store: Store, settings: AgentSettings) -> None:
    if store.find_one(id=AGENT_SETTINGS_ID) is None:
        store.insert_one(settings)
    else:
        store.update_one(settings)


@action("agents.upsert_voice_reply", issuer="service")
def upsert_voice_reply(store: Store, reply: VoiceReply) -> None:
    if store.find_one(id=reply.id) is None:
        store.insert_one(reply)
    else:
        store.update_one(reply)


@action("agents.update_voice_reply_playback", issuer="service")
def update_voice_reply_playback(
    store: Store,
    reply_id: str,
    *,
    played: bool | None = None,
    heard_char_offset: int | None = None,
) -> VoiceReply | None:
    existing = store.find_one(id=reply_id)
    if not isinstance(existing, VoiceReply):
        return None
    updates: dict[str, object] = {}
    if played is not None and played != existing.played:
        updates["played"] = played
    if heard_char_offset is not None:
        clamped = max(0, int(heard_char_offset))
        if clamped != existing.heard_char_offset:
            updates["heard_char_offset"] = clamped
    if not updates:
        return existing
    updated = attrs.evolve(existing, **updates)
    store.update_one(updated)
    return updated


@action("agents.remove_voice_reply", issuer="service")
def remove_voice_reply(store: Store, reply_id: str) -> VoiceReply | None:
    existing = store.find_one(id=reply_id)
    if isinstance(existing, VoiceReply):
        store.remove_one(existing)
        return existing
    return None

"""Service actions mutating the agent session store."""

from __future__ import annotations

import attrs
from sivkit.libs.action import action
from sivkit.storage.base_store import Store

from assistant.agents.backend import PermissionInfo, SessionInfo
from assistant.model.agent_control import AgentSession, PermissionRequest


def session_entity_id(backend: str, external_id: str) -> str:
    return f"{backend}:{external_id}"


def permission_entity_id(session_id: str, request_id: str) -> str:
    return f"perm:{session_id}:{request_id}"


def _upsert_session_entity(
    store: Store, session_id: str, backend: str, info: SessionInfo
) -> None:
    existing = store.find_one(id=session_id)
    last_message = existing.last_message if isinstance(existing, AgentSession) else ""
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
    )
    if existing is None:
        store.insert_one(updated)
    else:
        store.update_one(updated)


@action("agents.sync_sessions", issuer="service")
def sync_sessions(store: Store, backend: str, sessions: list[SessionInfo]) -> None:
    seen: set[str] = set()
    for info in sessions:
        sid = session_entity_id(backend, info.external_id)
        seen.add(sid)
        _upsert_session_entity(store, sid, backend, info)
    for existing in list(store.find()):
        if isinstance(existing, AgentSession) and existing.id not in seen:
            store.remove_one(existing)
        elif (
            isinstance(existing, PermissionRequest) and existing.session_id not in seen
        ):
            store.remove_one(existing)


@action("agents.upsert_session", issuer="service")
def upsert_session(store: Store, backend: str, session: SessionInfo) -> None:
    sid = session_entity_id(backend, session.external_id)
    _upsert_session_entity(store, sid, backend, session)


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
def clear_backend_entities(store: Store) -> None:
    for entity in list(store.find()):
        if isinstance(entity, (AgentSession, PermissionRequest)):
            store.remove_one(entity)

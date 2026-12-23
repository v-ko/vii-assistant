"""Desktop hub owning the synced agent roster, lazy per-session stores, and thin JSON-RPC."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sivkit.storage.in_memory_store import InMemoryStore
from sivkit.storage.starlette_sync import StarletteSyncEndpoint

from assistant.actions.agents import (
    append_last_message,
    clear_backend_entities,
    clear_permission,
    permission_entity_id,
    remove_session,
    session_entity_id,
    set_last_message,
    sync_sessions,
    upsert_agent_settings,
    upsert_permission,
    upsert_session,
)
from assistant.agents.backend import (
    AgentBackend,
    PermissionInfo,
    SessionInfo,
    Unsubscribe,
)
from assistant.model.agent_control import (
    AGENT_SETTINGS_ID,
    AgentSession,
    AgentSettings,
    PermissionRequest,
)

log = logging.getLogger(__name__)

DEFAULT_PHONE_MAX_TOOL_RESULT_CHARS = 4000
DEFAULT_CLIENT_PROMPT_TTL_S = 900.0
DEFAULT_MAX_CLIENT_PROMPTS = 128


@dataclass
class _LockSlot:
    lock: asyncio.Lock
    waiters: int = 0


@dataclass
class _ManagedSessionStore:
    session_id: str
    max_tool_result_chars: int | None
    store: InMemoryStore
    endpoint: StarletteSyncEndpoint
    unsubscribe: Unsubscribe | None
    refs: int = 0


class _BackendEventProxy:
    """Routes AgentEvents callbacks from one named backend into AgentSessionService."""

    def __init__(self, service: AgentSessionService, backend_name: str) -> None:
        self._service = service
        self._backend_name = backend_name

    def connection_changed(self, connected: bool) -> None:
        self._service._on_backend_connection_changed(self._backend_name, connected)

    def sessions_listed(self, sessions: list[SessionInfo]) -> None:
        self._service._on_backend_sessions_listed(self._backend_name, sessions)

    def session_changed(self, session: SessionInfo) -> None:
        self._service._on_backend_session_changed(self._backend_name, session)

    def session_removed(self, external_id: str) -> None:
        self._service._on_backend_session_removed(self._backend_name, external_id)

    def turn_started(self, external_id: str, turn_id: str) -> None:
        self._service._on_backend_turn_started(self._backend_name, external_id, turn_id)

    def reply_text(self, external_id: str, turn_id: str, text: str) -> None:
        self._service._on_backend_reply_text(
            self._backend_name, external_id, turn_id, text
        )

    def turn_ended(self, external_id: str, turn_id: str, how: str) -> None:
        self._service._on_backend_turn_ended(
            self._backend_name, external_id, turn_id, how
        )

    def permission_requested(self, permission: PermissionInfo) -> None:
        self._service._on_backend_permission_requested(self._backend_name, permission)

    def permission_cleared(self, external_session_id: str, request_id: str) -> None:
        self._service._on_backend_permission_cleared(
            self._backend_name, external_session_id, request_id
        )

    def catalog_updated(self, catalog: dict[str, Any]) -> None:
        self._service._on_backend_catalog_updated(self._backend_name, catalog)


_DEFAULT_KEYS = (
    "default_backend",
    "default_provider",
    "default_model",
    "default_effort_option_id",
    "default_effort",
    "default_workspace",
)


class AgentSessionService:
    """Owns the roster store, lazy per-session trajectory stores, and RPC command dispatch."""

    def __init__(
        self,
        store: InMemoryStore | None = None,
        *,
        phone_max_tool_result_chars: int = DEFAULT_PHONE_MAX_TOOL_RESULT_CHARS,
        initial_defaults: dict[str, Any] | None = None,
        on_defaults_changed: Callable[[dict[str, str]], None] | None = None,
    ) -> None:
        self.store = store or InMemoryStore()
        self.phone_max_tool_result_chars = phone_max_tool_result_chars
        self._on_defaults_changed = on_defaults_changed
        self._backends: dict[str, AgentBackend] = {}
        self._default_backend: str | None = None
        self._backend_tasks: dict[str, asyncio.Task] = {}
        self._connected_backends: set[str] = set()
        self._catalogs: dict[str, dict[str, Any]] = {}
        self._defaults: dict[str, str] = {
            k: str((initial_defaults or {}).get(k) or "") for k in _DEFAULT_KEYS
        }
        self._reply_turns: dict[str, str] = {}
        self._session_stores: dict[tuple[str, int | None], _ManagedSessionStore] = {}
        self._session_locks: dict[tuple[str, int | None], _LockSlot] = {}
        self._prompt_preprocessor: (
            Callable[[str, str, bool, str | None], str] | None
        ) = None
        self._sent_client_prompts: OrderedDict[tuple[str, str], tuple[str, float]] = (
            OrderedDict()
        )
        self._inflight_client_prompts: dict[tuple[str, str], asyncio.Future[str]] = {}
        self._sync_agent_settings()

    def set_prompt_preprocessor(
        self, hook: Callable[[str, str, bool, str | None], str] | None
    ) -> None:
        self._prompt_preprocessor = hook

    @property
    def connected(self) -> bool:
        return bool(self._connected_backends)

    def set_backend(self, backend: AgentBackend) -> None:
        self._backends = {backend.name: backend}
        self._default_backend = backend.name

    def add_backend(self, backend: AgentBackend, *, default: bool = False) -> None:
        self._backends[backend.name] = backend
        if default or self._default_backend is None:
            self._default_backend = backend.name

    def events_for(self, backend_name: str) -> _BackendEventProxy:
        return _BackendEventProxy(self, backend_name)

    def start(self) -> None:
        for name, backend in self._backends.items():
            if name not in self._backend_tasks:
                self._backend_tasks[name] = asyncio.ensure_future(backend.run())

    async def stop(self) -> None:
        tasks = list(self._backend_tasks.values())
        self._backend_tasks.clear()
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        managed_items = list(self._session_stores.values())
        self._session_stores.clear()
        self._session_locks.clear()
        for managed in managed_items:
            if managed.unsubscribe is not None:
                try:
                    await managed.unsubscribe()
                except Exception:  # noqa: BLE001
                    log.exception(
                        "failed to unsubscribe session store %s", managed.session_id
                    )

    # --- AgentEvents callbacks (single-backend default convenience) ------

    def connection_changed(self, connected: bool) -> None:
        self._on_backend_connection_changed(self._backend_name(), connected)

    def sessions_listed(self, sessions: list[SessionInfo]) -> None:
        self._on_backend_sessions_listed(self._backend_name(), sessions)

    def session_changed(self, session: SessionInfo) -> None:
        self._on_backend_session_changed(self._backend_name(), session)

    def session_removed(self, external_id: str) -> None:
        self._on_backend_session_removed(self._backend_name(), external_id)

    def turn_started(self, external_id: str, turn_id: str) -> None:
        self._on_backend_turn_started(self._backend_name(), external_id, turn_id)

    def reply_text(self, external_id: str, turn_id: str, text: str) -> None:
        self._on_backend_reply_text(self._backend_name(), external_id, turn_id, text)

    def turn_ended(self, external_id: str, turn_id: str, how: str) -> None:
        self._on_backend_turn_ended(self._backend_name(), external_id, turn_id, how)

    def permission_requested(self, permission: PermissionInfo) -> None:
        self._on_backend_permission_requested(self._backend_name(), permission)

    def permission_cleared(self, external_session_id: str, request_id: str) -> None:
        self._on_backend_permission_cleared(
            self._backend_name(), external_session_id, request_id
        )

    def catalog_updated(self, catalog: dict[str, Any]) -> None:
        self._on_backend_catalog_updated(self._backend_name(), catalog)

    # --- Per-backend event handlers --------------------------------------

    def _on_backend_connection_changed(
        self, backend_name: str, connected: bool
    ) -> None:
        if connected:
            self._connected_backends.add(backend_name)
        else:
            self._connected_backends.discard(backend_name)
            clear_backend_entities(self.store, backend_name)
            if self._catalogs.pop(backend_name, None) is not None:
                self._sync_agent_settings()

    def _on_backend_catalog_updated(
        self, backend_name: str, catalog: dict[str, Any]
    ) -> None:
        self._catalogs[backend_name] = catalog
        self._seed_missing_defaults(backend_name, catalog)
        self._sync_agent_settings()

    def _seed_missing_defaults(
        self, backend_name: str, catalog: dict[str, Any]
    ) -> None:
        if not self._defaults["default_backend"]:
            self._defaults["default_backend"] = backend_name
        if self._defaults["default_backend"] != backend_name:
            return
        projects = catalog.get("projects") or []
        if not self._defaults["default_workspace"] and projects:
            first_root = str(projects[0].get("workspaceRoot") or "")
            if first_root:
                self._defaults["default_workspace"] = first_root
        providers = catalog.get("providers") or []
        if not self._defaults["default_provider"] and providers:
            first_prov = providers[0]
            self._defaults["default_provider"] = str(first_prov.get("id") or "")
            models = first_prov.get("models") or []
            if models and not self._defaults["default_model"]:
                first_model = models[0]
                self._defaults["default_model"] = str(first_model.get("slug") or "")
                effort = first_model.get("effort")
                if isinstance(effort, dict):
                    self._defaults["default_effort_option_id"] = str(
                        effort.get("id") or ""
                    )
                    self._defaults["default_effort"] = str(
                        effort.get("defaultValue") or ""
                    )

    def _sync_agent_settings(self) -> None:
        ordered_backends = [self._catalogs[name] for name in sorted(self._catalogs)]
        settings = AgentSettings(
            id=AGENT_SETTINGS_ID,
            default_backend=self._defaults["default_backend"],
            default_provider=self._defaults["default_provider"],
            default_model=self._defaults["default_model"],
            default_effort_option_id=self._defaults["default_effort_option_id"],
            default_effort=self._defaults["default_effort"],
            default_workspace=self._defaults["default_workspace"],
            catalog_json=json.dumps({"backends": ordered_backends}),
        )
        upsert_agent_settings(self.store, settings)

    def update_agent_defaults(self, updates: dict[str, str]) -> dict[str, str]:
        changed = False
        for key in _DEFAULT_KEYS:
            if key in updates and updates[key] != self._defaults[key]:
                self._defaults[key] = updates[key]
                changed = True
        if changed:
            self._sync_agent_settings()
            if self._on_defaults_changed is not None:
                self._on_defaults_changed(dict(self._defaults))
        return dict(self._defaults)

    def _on_backend_sessions_listed(
        self, backend_name: str, sessions: list[SessionInfo]
    ) -> None:
        sync_sessions(
            self.store,
            backend_name,
            sessions,
            self._backend_capabilities(backend_name),
        )

    def _on_backend_session_changed(
        self, backend_name: str, session: SessionInfo
    ) -> None:
        upsert_session(
            self.store,
            backend_name,
            session,
            self._backend_capabilities(backend_name),
        )

    def _on_backend_session_removed(self, backend_name: str, external_id: str) -> None:
        remove_session(self.store, backend_name, external_id)

    def _on_backend_turn_started(
        self, backend_name: str, external_id: str, turn_id: str
    ) -> None:
        sid = session_entity_id(backend_name, external_id)
        self._reply_turns[sid] = turn_id
        set_last_message(self.store, sid, "")

    def _on_backend_reply_text(
        self, backend_name: str, external_id: str, turn_id: str, text: str
    ) -> None:
        sid = session_entity_id(backend_name, external_id)
        if self._reply_turns.get(sid) != turn_id:
            self._reply_turns[sid] = turn_id
            set_last_message(self.store, sid, text)
        else:
            append_last_message(self.store, sid, text)

    def _on_backend_turn_ended(
        self, _backend_name: str, external_id: str, turn_id: str, how: str
    ) -> None:
        log.debug("turn %s on %s ended (%s)", turn_id, external_id, how)

    def _on_backend_permission_requested(
        self, backend_name: str, permission: PermissionInfo
    ) -> None:
        upsert_permission(self.store, backend_name, permission)

    def _on_backend_permission_cleared(
        self, backend_name: str, external_session_id: str, request_id: str
    ) -> None:
        clear_permission(self.store, backend_name, external_session_id, request_id)

    # --- On-demand per-session trajectory store lifecycle ----------------

    @asynccontextmanager
    async def open_session_endpoint(
        self,
        session_id: str,
        *,
        max_tool_result_chars: int | None = None,
    ) -> AsyncIterator[StarletteSyncEndpoint]:
        """Acquire a ref-counted per-session trajectory sync endpoint, releasing on exit."""
        session = self._require_session(session_id)
        backend = self._require_backend_for(session)
        key = (session_id, max_tool_result_chars)
        slot = self._session_locks.get(key)
        if slot is None:
            slot = _LockSlot(lock=asyncio.Lock())
            self._session_locks[key] = slot
        slot.waiters += 1
        acquired: _ManagedSessionStore | None = None

        try:
            async with slot.lock:
                managed = self._session_stores.get(key)
                if managed is None:
                    store = InMemoryStore()
                    unsubscribe: Unsubscribe | None = None
                    if session.has_history:
                        unsubscribe = await backend.open_session_store(
                            session.external_id,
                            store,
                            max_tool_result_chars=max_tool_result_chars,
                        )
                    managed = _ManagedSessionStore(
                        session_id=session_id,
                        max_tool_result_chars=max_tool_result_chars,
                        store=store,
                        endpoint=StarletteSyncEndpoint(store, role="authority"),
                        unsubscribe=unsubscribe,
                        refs=1,
                    )
                    self._session_stores[key] = managed
                else:
                    managed.refs += 1
                acquired = managed

            yield acquired.endpoint
        finally:
            try:
                if acquired is not None:
                    async with slot.lock:
                        acquired.refs -= 1
                        if acquired.refs <= 0:
                            if self._session_stores.get(key) is acquired:
                                del self._session_stores[key]
                            if acquired.unsubscribe is not None:
                                await acquired.unsubscribe()
            finally:
                slot.waiters -= 1
                if (
                    slot.waiters == 0
                    and key not in self._session_stores
                    and self._session_locks.get(key) is slot
                ):
                    del self._session_locks[key]

    @property
    def open_session_store_count(self) -> int:
        """Number of currently hydrated per-session trajectory stores."""
        return len(self._session_stores)

    # --- Direct commands -------------------------------------------------

    async def create_session(
        self,
        working_directory: Path,
        *,
        backend_name: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        effort_option_id: str | None = None,
        effort: str | None = None,
    ) -> str:
        backend = self._require_backend(backend_name)
        model_selection: dict[str, Any] | None = None
        if provider and model:
            model_selection = {"instanceId": provider, "model": model}
            if effort_option_id and effort:
                model_selection["options"] = [{"id": effort_option_id, "value": effort}]
        external_id = await backend.create_session(
            working_directory, model_selection=model_selection
        )
        remembered: dict[str, str] = {
            "default_backend": backend.name,
            "default_workspace": str(working_directory),
        }
        if provider and model:
            remembered["default_provider"] = provider
            remembered["default_model"] = model
            remembered["default_effort_option_id"] = (
                effort_option_id if effort_option_id and effort else ""
            )
            remembered["default_effort"] = effort if effort_option_id and effort else ""
        self.update_agent_defaults(remembered)
        return session_entity_id(backend.name, external_id)

    async def send_prompt(
        self,
        session_id: str,
        text: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        voice: bool = False,
        interrupted_tail: str | None = None,
        client_message_id: str | None = None,
    ) -> str:
        dedup_key: tuple[str, str] | None = None
        if client_message_id:
            self._prune_client_prompts()
            dedup_key = (session_id, client_message_id)
            cached = self._sent_client_prompts.get(dedup_key)
            if cached is not None:
                self._sent_client_prompts.move_to_end(dedup_key)
                log.info(
                    "Deduplicated send_prompt retry for session=%s client_message_id=%s -> turn=%s",
                    session_id,
                    client_message_id,
                    cached[0],
                )
                return cached[0]
            inflight = self._inflight_client_prompts.get(dedup_key)
            if inflight is not None:
                return await asyncio.shield(inflight)

        session = self._require_session(session_id)
        backend = self._require_backend_for(session)
        if not session.can_prompt:
            raise PermissionError(f"Session {session_id} does not support prompts")

        inflight_fut: asyncio.Future[str] | None = None
        if dedup_key is not None:
            inflight_fut = asyncio.get_running_loop().create_future()
            self._inflight_client_prompts[dedup_key] = inflight_fut

        try:
            commit_cb: Callable[[], None] | None = None
            if self._prompt_preprocessor is not None:
                prepared = self._prompt_preprocessor(
                    session.id, text, voice, interrupted_tail
                )
                if isinstance(prepared, tuple):
                    outgoing_text, commit_cb = prepared
                else:
                    outgoing_text = prepared
            else:
                outgoing_text = text

            if attachments:
                turn_id = await backend.send_prompt(
                    session.external_id, outgoing_text, attachments=attachments
                )
            else:
                turn_id = await backend.send_prompt(session.external_id, outgoing_text)
            if commit_cb is not None:
                commit_cb()
            if dedup_key is not None:
                self._cache_client_prompt(dedup_key, turn_id)
            if inflight_fut is not None and not inflight_fut.done():
                inflight_fut.set_result(turn_id)
            return turn_id
        except Exception as exc:  # noqa: BLE001
            if inflight_fut is not None and not inflight_fut.done():
                inflight_fut.set_exception(exc)
                inflight_fut.exception()
            raise
        finally:
            if dedup_key is not None:
                self._inflight_client_prompts.pop(dedup_key, None)

    def _cache_client_prompt(self, key: tuple[str, str], turn_id: str) -> None:
        self._prune_client_prompts()
        self._sent_client_prompts[key] = (turn_id, time.monotonic())
        self._sent_client_prompts.move_to_end(key)
        while len(self._sent_client_prompts) > DEFAULT_MAX_CLIENT_PROMPTS:
            self._sent_client_prompts.popitem(last=False)

    def _prune_client_prompts(self) -> None:
        cutoff = time.monotonic() - DEFAULT_CLIENT_PROMPT_TTL_S
        stale = [
            key
            for key, (_turn_id, ts) in self._sent_client_prompts.items()
            if ts < cutoff
        ]
        for key in stale:
            self._sent_client_prompts.pop(key, None)

    async def cancel_turn(self, session_id: str) -> None:
        session = self._require_session(session_id)
        backend = self._require_backend_for(session)
        if not session.can_cancel:
            raise PermissionError(f"Session {session_id} does not support cancellation")
        await backend.cancel_turn(session.external_id)

    async def resolve_permission(
        self, permission_id: str, approved: bool, note: str = ""
    ) -> None:
        req = self.store.find_one(id=permission_id)
        if not isinstance(req, PermissionRequest):
            raise KeyError(f"Unknown permission request: {permission_id}")
        session = self._require_session(req.session_id)
        backend = self._require_backend_for(session)
        if not session.can_approve:
            raise PermissionError(
                f"Session {session.id} does not support permission approvals"
            )
        await backend.resolve_permission(
            session.external_id, req.request_id, approved, note
        )

    async def update_session_state(
        self,
        session_id: str,
        action: str,
        *,
        snoozed_until: str | None = None,
    ) -> None:
        session = self._require_session(session_id)
        backend = self._require_backend_for(session)
        updater = getattr(backend, "update_thread_state", None)
        if updater is None:
            raise PermissionError(
                f"Session {session_id} backend {session.backend!r} does not support state updates"
            )
        await updater(session.external_id, action, snoozed_until=snoozed_until)

    def get_session_open_url(self, session_id: str) -> str:
        session = self._require_session(session_id)
        backend = self._require_backend_for(session)
        return backend.open_url(session.external_id)

    # --- Thin JSON-RPC dispatcher ----------------------------------------

    async def handle_rpc(self, payload: Any) -> dict[str, Any]:
        """Execute one JSON-RPC request dict and return `{id, result}` or `{id, error}`."""
        if not isinstance(payload, dict):
            return _rpc_error(
                None, "invalid_request", "RPC message must be a JSON object"
            )
        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params")
        if not isinstance(method, str) or not method:
            return _rpc_error(req_id, "invalid_request", "Missing or invalid method")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _rpc_error(req_id, "invalid_params", "params must be a JSON object")

        try:
            result = await self._dispatch_rpc(method, params)
            return {"id": req_id, "result": result}
        except KeyError as exc:
            return _rpc_error(
                req_id, "not_found", str(exc.args[0] if exc.args else exc)
            )
        except PermissionError as exc:
            return _rpc_error(req_id, "forbidden", str(exc))
        except ValueError as exc:
            return _rpc_error(req_id, "invalid_params", str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("RPC method %s failed", method)
            return _rpc_error(req_id, "internal", str(exc))

    async def _dispatch_rpc(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        if method == "send_prompt":
            session_id = _require_str(params, "session_id")
            raw_text = params.get("text", "")
            if raw_text is None:
                raw_text = ""
            if not isinstance(raw_text, str):
                raise ValueError("text must be a string")
            text = raw_text.strip()
            raw_attachments = params.get("attachments")
            attachments: list[dict[str, Any]] | None = None
            if raw_attachments is not None:
                if not isinstance(raw_attachments, list):
                    raise ValueError("attachments must be a list")
                attachments = [a for a in raw_attachments if isinstance(a, dict)]
            if not text and not attachments:
                raise ValueError("Prompt text or attachments must not be empty")
            raw_voice = params.get("voice", False)
            if not isinstance(raw_voice, bool):
                raise ValueError("voice must be a boolean")
            interrupted_tail = _optional_str(params, "interrupted_tail")
            client_message_id = _optional_str(params, "client_message_id")
            turn_id = await self.send_prompt(
                session_id,
                text,
                attachments=attachments,
                voice=raw_voice,
                interrupted_tail=interrupted_tail,
                client_message_id=client_message_id,
            )
            return {"turn_id": turn_id}

        if method == "cancel_turn":
            session_id = _require_str(params, "session_id")
            await self.cancel_turn(session_id)
            return {"ok": True}

        if method == "resolve_permission":
            permission_id = _require_str(params, "permission_id")
            decision = _require_str(params, "decision")
            if decision not in ("approve", "deny"):
                raise ValueError("decision must be 'approve' or 'deny'")
            note = params.get("note", "")
            if not isinstance(note, str):
                raise ValueError("note must be a string")
            await self.resolve_permission(
                permission_id, approved=decision == "approve", note=note.strip()
            )
            return {"ok": True}

        if method == "create_session":
            raw_cwd = params.get("working_directory")
            if raw_cwd is not None and not isinstance(raw_cwd, str):
                raise ValueError("working_directory must be a string")
            working_directory = (
                raw_cwd.strip()
                if isinstance(raw_cwd, str) and raw_cwd.strip()
                else self._defaults["default_workspace"]
            )
            if not working_directory:
                raise ValueError("working_directory must not be empty")
            backend_name = _optional_str(params, "backend")
            provider = _optional_str(params, "provider")
            model = _optional_str(params, "model")
            effort_option_id = _optional_str(params, "effort_option_id")
            effort = _optional_str(params, "effort")
            if (provider is None) != (model is None):
                raise ValueError("provider and model must be provided together")
            session_id = await self.create_session(
                Path(working_directory),
                backend_name=backend_name,
                provider=provider,
                model=model,
                effort_option_id=effort_option_id,
                effort=effort,
            )
            return {"session_id": session_id}

        if method == "set_agent_defaults":
            updates: dict[str, str] = {}
            for key in _DEFAULT_KEYS:
                if key in params:
                    val = params[key]
                    if not isinstance(val, str):
                        raise ValueError(f"{key} must be a string")
                    updates[key] = val.strip()
            defaults = self.update_agent_defaults(updates)
            return {"defaults": defaults}

        if method == "set_session_state":
            session_id = _require_str(params, "session_id")
            state_action = _require_str(params, "action")
            snoozed_until = _optional_str(params, "snoozed_until")
            await self.update_session_state(
                session_id, state_action, snoozed_until=snoozed_until
            )
            return {"ok": True}

        if method == "get_session_open_url":
            session_id = _require_str(params, "session_id")
            return {"url": self.get_session_open_url(session_id)}

        raise ValueError(f"Unknown RPC method: {method}")

    # --- Helpers ---------------------------------------------------------

    def _backend_name(self) -> str:
        return self._default_backend or "unknown"

    def _backend_capabilities(self, backend_name: str):
        backend = self._backends.get(backend_name)
        return backend.capabilities if backend else None

    def _require_backend(self, backend_name: str | None = None) -> AgentBackend:
        name = backend_name or self._default_backend
        if name is None or name not in self._backends:
            raise RuntimeError(
                f"Agent backend {name!r} is not configured"
                if name
                else "No agent backend configured"
            )
        return self._backends[name]

    def _require_backend_for(self, session: AgentSession) -> AgentBackend:
        backend = self._backends.get(session.backend)
        if backend is None:
            raise KeyError(
                f"Session {session.id} belongs to unconfigured backend {session.backend!r}"
            )
        return backend

    def _require_session(self, session_id: str) -> AgentSession:
        entity = self.store.find_one(id=session_id)
        if not isinstance(entity, AgentSession):
            raise KeyError(f"Unknown agent session: {session_id}")
        return entity


def _require_str(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing or invalid {key}")
    return value


def _optional_str(params: dict[str, Any], key: str) -> str | None:
    value = params.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    trimmed = value.strip()
    return trimmed or None


def _rpc_error(req_id: Any, code: str, message: str) -> dict[str, Any]:
    return {"id": req_id, "error": {"code": code, "message": message}}

"""T3 Code WebSocket RPC implementation of AgentBackend."""

from __future__ import annotations

import asyncio
import datetime
import logging
import mimetypes
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from sivkit.storage.base_store import Store
from sivkit.storage.blob_store import BlobStore, UnsafePath

from assistant.agents.backend import (
    COMPLETE,
    ERROR,
    AgentEvents,
    PermissionInfo,
    Unsubscribe,
)
from assistant.agents.t3_connection import (
    T3Connection,
    T3RpcError,
    T3ServerEndpoint,
    T3TokenProvider,
    default_t3_home,
    find_local_t3_server,
)
from assistant.agents.t3_mapper import (
    T3_CAPABILITIES,
    is_active_t3_thread,
    map_pending_permission,
    map_projection_to_entities,
    map_session_info,
    reconcile_trajectory_store,
)
from assistant.model.trajectory import Message

log = logging.getLogger(__name__)

ThreadFilter = Callable[[dict[str, Any]], bool]
_SAFE_ATTACHMENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass
class _SessionWatch:
    external_id: str
    store: Store
    max_tool_result_chars: int | None
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    attach_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    hydrated: asyncio.Event = field(default_factory=asyncio.Event)
    error: Exception | None = None
    conn: T3Connection | None = None
    stream_id: str | None = None
    active_attempt: object | None = None
    projection: dict[str, Any] = field(default_factory=dict)
    closed: bool = False
    reattach_task: asyncio.Task[None] | None = None


def _normalize_project_path(path: str) -> str:
    """Normalize POSIX or Windows paths for cross-platform project-root matching."""
    norm = path.strip().replace("\\", "/")
    if not norm:
        return ""
    is_win_path = (len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha()) or (
        norm.startswith("//")
    )
    if is_win_path:
        norm = norm.lower()
    # Strip trailing slashes while preserving "/" and drive root "c:/".
    if len(norm) > 1 and not (len(norm) == 3 and norm[1:] == ":/"):
        norm = norm.rstrip("/")
        if len(norm) == 2 and norm[1] == ":":
            norm += "/"
    return norm


class T3Backend:
    """Connects Vii desktop to the local T3 Code server over Effect WebSocket RPC."""

    name = "t3"
    capabilities = T3_CAPABILITIES

    def __init__(
        self,
        events: AgentEvents,
        *,
        t3_home: Path | None = None,
        token_provider: T3TokenProvider | None = None,
        endpoint_finder: Callable[[], T3ServerEndpoint | None] | None = None,
        session_filter: ThreadFilter | None = None,
        blob_store_getter: Callable[[], BlobStore] | None = None,
        retry_delay: float = 5.0,
    ) -> None:
        self._events = events
        self._t3_home = t3_home
        self._token_provider = token_provider or T3TokenProvider(t3_home=t3_home)
        self._find_endpoint = endpoint_finder or (lambda: find_local_t3_server(t3_home))
        self._session_filter = session_filter
        self._blob_store_getter = blob_store_getter
        self._retry_delay = retry_delay

        self._endpoint: T3ServerEndpoint | None = None
        self._connection: T3Connection | None = None
        self._environment_id: str | None = None
        self._projects: dict[str, dict[str, Any]] = {}
        self._providers: list[dict[str, Any]] = []
        self._threads: dict[str, dict[str, Any]] = {}
        self._pending_permissions: dict[str, str] = {}  # thread_id -> request_id
        self._last_previews: dict[str, tuple[str, str]] = (
            {}
        )  # thread_id -> (preview_key, full_text)
        self._watches: list[_SessionWatch] = []

    async def run(self) -> None:
        while True:
            endpoint = self._find_endpoint()
            if endpoint is not None:
                try:
                    await self._serve(endpoint)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.info("T3 backend connection failed: %s", exc)
            await asyncio.sleep(self._retry_delay)

    async def _serve(self, endpoint: T3ServerEndpoint) -> None:
        conn = T3Connection(self._token_provider)
        self._projects.clear()
        self._providers.clear()
        self._threads.clear()
        self._pending_permissions.clear()
        self._last_previews.clear()
        shell_ready = asyncio.Event()
        shell_ended = asyncio.Event()
        shell_error: list[Exception] = []

        async def _on_shell_value(value: Any) -> None:
            if not isinstance(value, dict):
                return
            kind = value.get("kind")
            if kind == "snapshot" and isinstance(value.get("snapshot"), dict):
                is_project_only_patch = (
                    "resolvedRepositoryIdentityRoots" in value
                    and not value["snapshot"].get("threads")
                )
                self._apply_shell_snapshot(
                    value["snapshot"],
                    initial=not shell_ready.is_set(),
                    projects_only=is_project_only_patch,
                )
                shell_ready.set()
            elif kind == "events" and isinstance(value.get("events"), list):
                for ev in value["events"]:
                    if isinstance(ev, dict):
                        self._apply_shell_event(ev)
            else:
                self._apply_shell_event(value)

        def _on_shell_exit(err: Exception | None) -> None:
            shell_error.append(
                err or ConnectionError("T3 shell subscription ended unexpectedly")
            )
            shell_ready.set()
            shell_ended.set()

        try:
            await conn.connect(endpoint)
            self._endpoint = endpoint
            self._connection = conn
            await conn.subscribe(
                "orchestration.subscribeShell",
                {},
                _on_shell_value,
                on_exit=_on_shell_exit,
            )
            await asyncio.wait_for(shell_ready.wait(), timeout=15.0)
            if shell_error:
                raise shell_error[0]
            await self._fetch_provider_catalog(conn)
            self._emit_catalog()
            self._events.connection_changed(True)
            # Rehydrate any open per-session trajectory watches across reconnect.
            for watch in list(self._watches):
                if not watch.closed:
                    try:
                        await self._attach_watch(conn, watch)
                    except Exception as exc:  # noqa: BLE001
                        log.warning(
                            "Failed to reattach T3 watch for %s: %s",
                            watch.external_id,
                            exc,
                        )
            closed_waiter = asyncio.create_task(conn.closed.wait())
            shell_waiter = asyncio.create_task(shell_ended.wait())
            try:
                done, pending = await asyncio.wait(
                    {closed_waiter, shell_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                for task in pending:
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                if shell_ended.is_set() and shell_error:
                    log.info("T3 shell stream ended; reconnecting: %s", shell_error[0])
            finally:
                for task in (closed_waiter, shell_waiter):
                    if not task.done():
                        task.cancel()
        finally:
            for watch in self._watches:
                if watch.conn is conn:
                    watch.conn = None
                    watch.stream_id = None
            await conn.close()
            if self._connection is conn:
                self._connection = None
                self._events.connection_changed(False)

    def _require_connection(self) -> T3Connection:
        if self._connection is None:
            raise ConnectionError("vii is not connected to the local T3 Code server")
        return self._connection

    def _passes_filter(self, thread: dict[str, Any]) -> bool:
        if not is_active_t3_thread(thread):
            return False
        if self._session_filter is not None:
            return bool(self._session_filter(thread))
        return True

    def _project_roots(self) -> dict[str, str]:
        return {
            pid: str(proj.get("workspaceRoot") or "")
            for pid, proj in self._projects.items()
        }

    # --- Shell snapshot & updates ----------------------------------------

    def _apply_shell_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        initial: bool,
        projects_only: bool = False,
    ) -> None:
        changed_projects: set[str] = set()
        for proj in snapshot.get("projects") or []:
            if isinstance(proj, dict) and proj.get("id"):
                pid = str(proj["id"])
                prev_root = str(
                    (self._projects.get(pid) or {}).get("workspaceRoot") or ""
                )
                self._projects[pid] = proj
                new_root = str(proj.get("workspaceRoot") or "")
                if prev_root != new_root:
                    changed_projects.add(pid)

        if projects_only:
            if changed_projects:
                self._refresh_sessions_for_projects(changed_projects)
                self._emit_catalog()
            return

        visible_threads: dict[str, dict[str, Any]] = {}
        for thread in snapshot.get("threads") or []:
            if (
                isinstance(thread, dict)
                and thread.get("id")
                and self._passes_filter(thread)
            ):
                visible_threads[str(thread["id"])] = thread
        self._threads = visible_threads

        roots = self._project_roots()
        sessions = [map_session_info(t, roots) for t in self._threads.values()]
        self._events.sessions_listed(sessions)

        # Sync pending permissions from snapshot.
        new_perms: dict[str, PermissionInfo] = {}
        for tid, thread in self._threads.items():
            perm = map_pending_permission(tid, thread.get("pendingRuntimeRequest"))
            if perm is not None:
                new_perms[tid] = perm
        for old_tid, old_req in list(self._pending_permissions.items()):
            if old_tid not in new_perms or new_perms[old_tid].request_id != old_req:
                self._events.permission_cleared(old_tid, old_req)
        self._pending_permissions = {tid: p.request_id for tid, p in new_perms.items()}
        for perm in new_perms.values():
            self._events.permission_requested(perm)

        # Drop preview tracking for threads no longer in the roster and seed current previews.
        for tid in list(self._last_previews):
            if tid not in self._threads:
                self._last_previews.pop(tid, None)
        if initial:
            self._last_previews.clear()
        for tid, thread in self._threads.items():
            self._sync_preview(tid, thread, force_reset=initial)

    def _apply_shell_event(self, payload: dict[str, Any]) -> None:
        kind = str(payload.get("kind") or "")
        event = (
            payload.get("event") if isinstance(payload.get("event"), dict) else payload
        )

        if kind == "project.updated" or (
            isinstance(event.get("project"), dict) and event["project"].get("id")
        ):
            proj = payload.get("project") or event.get("project")
            if isinstance(proj, dict) and proj.get("id"):
                pid = str(proj["id"])
                prev_root = str(
                    (self._projects.get(pid) or {}).get("workspaceRoot") or ""
                )
                self._projects[pid] = proj
                new_root = str(proj.get("workspaceRoot") or "")
                if prev_root != new_root:
                    self._refresh_sessions_for_projects({pid})
                self._emit_catalog()
            if kind == "project.updated":
                return

        if kind == "project.removed":
            pid = str(payload.get("projectId") or event.get("projectId") or "")
            if pid and pid in self._projects:
                self._projects.pop(pid, None)
                self._refresh_sessions_for_projects({pid})
                self._emit_catalog()
            return

        location = str(payload.get("location") or event.get("location") or "")
        if kind == "thread.removed":
            removed_id = payload.get("threadId") or event.get("threadId")
            if removed_id:
                self._remove_thread(str(removed_id))
            return

        thread = (
            payload.get("thread")
            if isinstance(payload.get("thread"), dict)
            else event.get("thread")
        )
        if isinstance(thread, dict) and thread.get("id"):
            tid = str(thread["id"])
            if location in ("archive", "archived") or not self._passes_filter(thread):
                self._remove_thread(tid)
                return
            prev = self._threads.get(tid)
            self._threads[tid] = thread
            self._events.session_changed(
                map_session_info(thread, self._project_roots())
            )
            self._sync_thread_permission(tid, thread.get("pendingRuntimeRequest"))
            self._emit_shell_message_update(tid, prev, thread)
            return

        ev_kind = kind or str(event.get("type") or "")
        removed_id = event.get("removedThreadId") or (
            event.get("threadId")
            if ev_kind.endswith(("deleted", "removed", "archived"))
            else None
        )
        if removed_id:
            self._remove_thread(str(removed_id))

    def _refresh_sessions_for_projects(self, project_ids: set[str]) -> None:
        roots = self._project_roots()
        for thread in self._threads.values():
            if str(thread.get("projectId") or "") in project_ids:
                self._events.session_changed(map_session_info(thread, roots))

    def _remove_thread(self, tid: str) -> None:
        self._threads.pop(tid, None)
        self._last_previews.pop(tid, None)
        old_req = self._pending_permissions.pop(tid, None)
        if old_req:
            self._events.permission_cleared(tid, old_req)
        self._events.session_removed(tid)

    def _sync_thread_permission(
        self, tid: str, runtime_request: dict[str, Any] | None
    ) -> None:
        perm = map_pending_permission(tid, runtime_request)
        old_req = self._pending_permissions.get(tid)
        if perm is None:
            if old_req:
                self._pending_permissions.pop(tid, None)
                self._events.permission_cleared(tid, old_req)
            return
        if old_req and old_req != perm.request_id:
            self._events.permission_cleared(tid, old_req)
        self._pending_permissions[tid] = perm.request_id
        self._events.permission_requested(perm)

    def _sync_preview_text(
        self, tid: str, preview_key: str, text: str, *, force_reset: bool = False
    ) -> None:
        if not text:
            return
        prev = self._last_previews.get(tid)
        if not force_reset and prev is not None:
            prev_key, prev_text = prev
            if prev_key == preview_key:
                if text == prev_text:
                    return
                if text.startswith(prev_text):
                    delta = text[len(prev_text) :]
                    self._last_previews[tid] = (preview_key, text)
                    self._events.reply_text(tid, preview_key, delta)
                    return
        self._last_previews[tid] = (preview_key, text)
        self._events.turn_started(tid, preview_key)
        self._events.reply_text(tid, preview_key, text)

    def _sync_preview(
        self, tid: str, thread: dict[str, Any], *, force_reset: bool = False
    ) -> None:
        latest = thread.get("latestVisibleMessage")
        if not isinstance(latest, dict):
            return
        role = str(latest.get("role") or "assistant").lower()
        if role == "user":
            return
        text = str(latest.get("text") or "")
        if not text:
            return
        preview_key = str(latest.get("id") or thread.get("latestRunId") or "preview")
        self._sync_preview_text(tid, preview_key, text, force_reset=force_reset)

    def _emit_shell_message_update(
        self, tid: str, prev: dict[str, Any] | None, thread: dict[str, Any]
    ) -> None:
        self._sync_preview(tid, thread, force_reset=False)
        prev_status = prev.get("status") if prev else None
        cur_status = thread.get("status")
        if prev_status != cur_status and cur_status in ("completed", "failed"):
            run_id = str(thread.get("latestRunId") or "")
            self._events.turn_ended(
                tid, run_id, ERROR if cur_status == "failed" else COMPLETE
            )

    # --- Per-session trajectory store (atomic subscribe-before-snapshot) -

    async def open_session_store(
        self,
        external_id: str,
        store: Store,
        *,
        max_tool_result_chars: int | None = None,
    ) -> Unsubscribe:
        conn = self._require_connection()
        watch = _SessionWatch(
            external_id=external_id,
            store=store,
            max_tool_result_chars=max_tool_result_chars,
        )
        self._watches.append(watch)
        try:
            await self._attach_watch(conn, watch)
            await asyncio.wait_for(watch.hydrated.wait(), timeout=15.0)
            if watch.error is not None:
                raise watch.error
        except BaseException:
            await asyncio.shield(self._close_watch(watch))
            raise

        async def _unsubscribe() -> None:
            await self._close_watch(watch)

        return _unsubscribe

    async def _attach_watch(
        self, conn: T3Connection, watch: _SessionWatch
    ) -> asyncio.Event:
        attempt = object()
        attempt_hydrated = asyncio.Event()
        exited = False

        async with watch.attach_lock:
            if watch.closed:
                return attempt_hydrated
            watch.active_attempt = attempt
            watch.conn = conn
            watch.stream_id = None

            async def _on_thread_value(value: Any) -> None:
                async with watch.write_lock:
                    if (
                        watch.closed
                        or watch.active_attempt is not attempt
                        or not isinstance(value, dict)
                    ):
                        return
                    kind = value.get("kind")
                    changed = False
                    got_snapshot = False
                    if kind == "snapshot" and isinstance(value.get("projection"), dict):
                        watch.projection = value["projection"]
                        changed = True
                        got_snapshot = True
                    elif kind in ("delta", "event"):
                        changed = self._apply_thread_delta(watch.projection, value)
                    elif kind == "events" and isinstance(value.get("events"), list):
                        for ev in value["events"]:
                            if isinstance(ev, dict):
                                changed = (
                                    self._apply_thread_delta(watch.projection, ev)
                                    or changed
                                )
                    else:
                        return
                    if not changed:
                        return
                    entities = map_projection_to_entities(
                        watch.projection,
                        max_tool_result_chars=watch.max_tool_result_chars,
                    )
                    reconcile_trajectory_store(watch.store, entities)
                    # Keep the roster's assistant preview fresh from the live thread stream
                    # (T3 v0.1.12 shell snapshots emit latestVisibleMessage=null).
                    latest_asst = next(
                        (
                            e
                            for e in reversed(entities)
                            if isinstance(e, Message)
                            and e.role == "assistant"
                            and e.kind == "text"
                            and e.text
                        ),
                        None,
                    )
                    if latest_asst is not None:
                        self._sync_preview_text(
                            watch.external_id,
                            latest_asst.external_id or latest_asst.id,
                            latest_asst.text,
                        )
                    if got_snapshot:
                        attempt_hydrated.set()
                        watch.hydrated.set()

            def _on_thread_exit(err: Exception | None) -> None:
                nonlocal exited
                exited = True
                if watch.closed or watch.active_attempt is not attempt:
                    return
                watch.conn = None
                watch.stream_id = None
                if not watch.hydrated.is_set():
                    watch.error = err or T3RpcError(
                        f"T3 thread stream for {watch.external_id} ended before snapshot"
                    )
                    attempt_hydrated.set()
                    watch.hydrated.set()
                    return
                attempt_hydrated.set()
                # If the socket is still live and no recovery loop owns this watch, start one.
                if self._connection is conn and not conn.closed.is_set():
                    if watch.reattach_task is None or watch.reattach_task.done():
                        watch.reattach_task = asyncio.create_task(
                            self._recover_watch(conn, watch)
                        )

            stream_id = await conn.subscribe(
                "orchestration.subscribeThread",
                {"threadId": watch.external_id},
                _on_thread_value,
                on_exit=_on_thread_exit,
            )
            if exited or watch.closed or watch.active_attempt is not attempt:
                if not exited:
                    await conn.unsubscribe(stream_id)
                return attempt_hydrated
            watch.stream_id = stream_id
            return attempt_hydrated

    async def _recover_watch(self, conn: T3Connection, watch: _SessionWatch) -> None:
        delay = min(self._retry_delay, 1.0)
        try:
            while (
                not watch.closed
                and self._connection is conn
                and not conn.closed.is_set()
            ):
                await asyncio.sleep(delay)
                if watch.closed or self._connection is not conn or conn.closed.is_set():
                    return
                try:
                    attempt_hydrated = await self._attach_watch(conn, watch)
                    await asyncio.wait_for(attempt_hydrated.wait(), timeout=15.0)
                    if watch.stream_id is not None and watch.conn is conn:
                        return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    log.warning(
                        "Failed to recover T3 thread watch %s: %s",
                        watch.external_id,
                        exc,
                    )
                delay = min(delay * 2, max(self._retry_delay, 5.0))
        finally:
            if watch.reattach_task is asyncio.current_task():
                watch.reattach_task = None

    async def _close_watch(self, watch: _SessionWatch) -> None:
        async with watch.write_lock:
            if watch.closed:
                return
            watch.closed = True
            watch.active_attempt = None
            conn = watch.conn
            stream_id = watch.stream_id
            watch.conn = None
            watch.stream_id = None
            reattach_task = watch.reattach_task
            watch.reattach_task = None
        if reattach_task is not None and not reattach_task.done():
            reattach_task.cancel()
        if watch in self._watches:
            self._watches.remove(watch)
        if conn is not None and stream_id is not None:
            await conn.unsubscribe(stream_id)

    def _apply_thread_delta(
        self, projection: dict[str, Any], payload: dict[str, Any]
    ) -> bool:
        """Apply incremental T3 thread event/delta updates onto the cached projection."""
        if isinstance(payload.get("projection"), dict):
            projection.clear()
            projection.update(payload["projection"])
            return True

        event = (
            payload.get("event") if isinstance(payload.get("event"), dict) else payload
        )
        changed = False

        # T3 Orchestration V2 typed event envelope: {"type": "turn-item.updated", "payload": {...}}
        ev_type = str(event.get("type") or "")
        ev_payload = event.get("payload")
        if isinstance(ev_payload, dict):
            if ev_type.startswith("turn-item.") and ev_payload.get("id"):
                self._upsert_by_id(projection.setdefault("turnItems", []), ev_payload)
                if isinstance(projection.get("visibleTurnItems"), list):
                    self._upsert_visible_item(
                        projection["visibleTurnItems"], ev_payload
                    )
                changed = True
            elif ev_type.startswith("run.") and ev_payload.get("id"):
                self._upsert_by_id(projection.setdefault("runs", []), ev_payload)
                changed = True
            elif ev_type.startswith("message.") and ev_payload.get("id"):
                self._upsert_by_id(projection.setdefault("messages", []), ev_payload)
                changed = True
            elif ev_type.startswith("runtime-request.") and ev_payload.get("id"):
                self._upsert_by_id(
                    projection.setdefault("runtimeRequests", []), ev_payload
                )
                changed = True
            elif ev_type == "thread.updated":
                projection["thread"] = ev_payload
                changed = True

        if isinstance(event.get("run"), dict):
            self._upsert_by_id(projection.setdefault("runs", []), event["run"])
            changed = True
        if isinstance(event.get("turnItem"), dict):
            self._upsert_by_id(
                projection.setdefault("turnItems", []), event["turnItem"]
            )
            changed = True
        if isinstance(event.get("message"), dict):
            self._upsert_by_id(projection.setdefault("messages", []), event["message"])
            changed = True

        # Incremental text append fallback if a server emits delta chunks.
        delta_source = ev_payload if isinstance(ev_payload, dict) else event
        delta_text = delta_source.get("delta") or delta_source.get("textDelta")
        target_id = (
            delta_source.get("itemId")
            or delta_source.get("turnItemId")
            or delta_source.get("messageId")
        )
        if isinstance(delta_text, str) and target_id:
            target_str = str(target_id)
            for item in projection.setdefault("turnItems", []):
                if isinstance(item, dict) and (
                    str(item.get("id")) == target_str
                    or str(item.get("messageId")) == target_str
                ):
                    item["text"] = str(item.get("text") or "") + delta_text
                    if delta_source.get("status"):
                        item["status"] = delta_source["status"]
                    return True
            for msg in projection.setdefault("messages", []):
                if isinstance(msg, dict) and str(msg.get("id")) == target_str:
                    msg["text"] = str(msg.get("text") or "") + delta_text
                    return True

        return changed

    @staticmethod
    def _upsert_by_id(items: list[dict[str, Any]], entry: dict[str, Any]) -> None:
        entry_id = entry.get("id")
        if not entry_id:
            return
        for idx, existing in enumerate(items):
            if isinstance(existing, dict) and existing.get("id") == entry_id:
                items[idx] = entry
                return
        items.append(entry)

    @staticmethod
    def _upsert_visible_item(
        visible_items: list[dict[str, Any]], item: dict[str, Any]
    ) -> None:
        item_id = item.get("id")
        if not item_id:
            return
        max_pos = -1
        for entry in visible_items:
            if not isinstance(entry, dict):
                continue
            pos = entry.get("position")
            if isinstance(pos, int) and pos > max_pos:
                max_pos = pos
            existing = entry.get("item")
            if (
                isinstance(existing, dict) and existing.get("id") == item_id
            ) or entry.get("sourceItemId") == item_id:
                entry["item"] = item
                return
        visible_items.append(
            {
                "position": max_pos + 1,
                "visibility": "local",
                "sourceItemId": item_id,
                "item": item,
            }
        )

    # --- Commands (T3 Orchestration V2 schema) ---------------------------

    async def create_session(
        self,
        working_directory: Path,
        *,
        model_selection: dict[str, Any] | None = None,
    ) -> str:
        conn = self._require_connection()
        resolved = str(working_directory.resolve())
        project_id = self._match_project_id(resolved)
        if project_id is None:
            raise ValueError(f"No T3 project matches working directory: {resolved}")
        resolved_selection = (
            _normalize_model_selection(model_selection)
            if model_selection is not None
            else self._default_model_selection(project_id)
        )
        if resolved_selection is None:
            raise ValueError(
                f"T3 project {project_id} has no default model selection configured"
            )
        thread_id = str(uuid.uuid4())
        cmd: dict[str, Any] = {
            "type": "thread.create",
            "commandId": str(uuid.uuid4()),
            "threadId": thread_id,
            "projectId": project_id,
            "title": working_directory.name or "New thread",
            "modelSelection": resolved_selection,
            "runtimeMode": "full-access",
            "interactionMode": "default",
            "branch": None,
            "worktreePath": None,
            "createdBy": "user",
            "creationSource": "web",
        }
        await conn.request("orchestration.dispatchCommand", cmd)
        return thread_id

    def _get_blob_store(self) -> BlobStore:
        if self._blob_store_getter is not None:
            return self._blob_store_getter()
        from assistant.facade import vii

        return vii.chat_blobs

    async def _upload_attachment(
        self, conn: T3Connection, ref: dict[str, Any]
    ) -> dict[str, Any]:
        if self._endpoint is None:
            raise ConnectionError("vii is not connected to the local T3 Code server")
        rel_path = str(ref.get("path") or "").strip()
        if not rel_path:
            raise ValueError("Attachment is missing 'path'")
        blob_store = self._get_blob_store()
        try:
            abs_path = blob_store.get_path(rel_path)
        except UnsafePath as exc:
            raise ValueError(f"Unsafe attachment path: {rel_path}") from exc
        if abs_path is None:
            raise KeyError(f"Attachment blob not found: {rel_path}")
        data = await asyncio.to_thread(abs_path.read_bytes)
        mime = str(
            ref.get("mime")
            or mimetypes.guess_type(abs_path.name)[0]
            or "application/octet-stream"
        )
        att_type = "image" if mime.startswith("image/") else "file"
        name = str(ref.get("name") or abs_path.name)
        prep = await conn.request(
            "attachments.createUploadUrl",
            {
                "type": att_type,
                "name": name,
                "mimeType": mime,
                "sizeBytes": len(data),
            },
        )
        if not isinstance(prep, dict) or not prep.get("attachmentId"):
            raise T3RpcError("T3 attachments.createUploadUrl returned invalid payload")
        attachment_id = str(prep["attachmentId"])
        upload_url = prep.get("uploadUrl")
        if not isinstance(upload_url, str) or not upload_url:
            rel_url = str(prep.get("relativeUrl") or "")
            if not rel_url:
                raise T3RpcError("T3 attachments.createUploadUrl missing upload URL")
            upload_url = f"{self._endpoint.origin}{rel_url}"
        token = await asyncio.to_thread(
            self._token_provider.get_token, self._endpoint.origin, force_refresh=False
        )
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                upload_url,
                content=data,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": mime,
                },
            )
            resp.raise_for_status()
        return {
            "type": att_type,
            "id": attachment_id,
            "name": name,
            "mimeType": mime,
            "sizeBytes": len(data),
        }

    async def fetch_attachment(self, attachment_id: str) -> tuple[bytes, str]:
        if (
            not attachment_id
            or ".." in attachment_id
            or not _SAFE_ATTACHMENT_ID_RE.fullmatch(attachment_id)
        ):
            raise ValueError(f"Invalid attachment id: {attachment_id!r}")
        attachments_dir = (
            (self._t3_home or default_t3_home()) / "userdata" / "attachments"
        ).resolve()
        candidate: Path | None = None
        if attachments_dir.is_dir():
            direct = (attachments_dir / attachment_id).resolve()
            if direct.parent == attachments_dir and direct.is_file():
                candidate = direct
            else:
                for match in sorted(attachments_dir.glob(f"{attachment_id}.*")):
                    resolved = match.resolve()
                    if resolved.parent == attachments_dir and resolved.is_file():
                        candidate = resolved
                        break
        if candidate is None:
            raise FileNotFoundError(f"T3 attachment not found: {attachment_id}")
        data = await asyncio.to_thread(candidate.read_bytes)
        mime = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        return data, mime

    async def send_prompt(
        self,
        external_id: str,
        text: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str:
        conn = self._require_connection()
        uploaded_attachments: list[dict[str, Any]] = []
        for ref in attachments or []:
            uploaded_attachments.append(await self._upload_attachment(conn, ref))
        command_id = str(uuid.uuid4())
        message_id = str(uuid.uuid4())
        thread = self._threads.get(external_id) or {}
        dispatch_mode = (
            {"type": "queue_after_active"}
            if thread.get("activeRunId")
            else {"type": "start_immediately"}
        )
        await conn.request(
            "orchestration.dispatchCommand",
            {
                "type": "message.dispatch",
                "commandId": command_id,
                "threadId": external_id,
                "messageId": message_id,
                "text": text,
                "attachments": uploaded_attachments,
                "createdBy": "user",
                "creationSource": "web",
                "dispatchMode": dispatch_mode,
            },
        )
        return command_id

    async def cancel_turn(self, external_id: str, turn_id: str | None = None) -> None:
        conn = self._require_connection()
        thread = self._threads.get(external_id) or {}
        run_id = turn_id or thread.get("activeRunId") or thread.get("latestRunId")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError(f"No active run to cancel for T3 thread {external_id}")
        await conn.request(
            "orchestration.dispatchCommand",
            {
                "type": "run.interrupt",
                "commandId": str(uuid.uuid4()),
                "threadId": external_id,
                "runId": run_id,
            },
        )

    async def resolve_permission(
        self,
        external_id: str,
        request_id: str,
        approved: bool,
        note: str = "",
    ) -> None:
        conn = self._require_connection()
        cmd: dict[str, Any] = {
            "type": "runtime-request.respond",
            "commandId": str(uuid.uuid4()),
            "threadId": external_id,
            "requestId": request_id,
            "decision": "accept" if approved else "decline",
        }
        trimmed_note = note.strip()
        # T3 v0.1.12 accepts `feedback` only on nonblank declines where feedback is supported.
        pending = (self._threads.get(external_id) or {}).get("pendingRuntimeRequest")
        supports_feedback = not (
            isinstance(pending, dict) and pending.get("supportsFeedback") is False
        )
        if not approved and trimmed_note and supports_feedback:
            cmd["feedback"] = trimmed_note
        await conn.request("orchestration.dispatchCommand", cmd)
        if self._pending_permissions.get(external_id) == request_id:
            self._pending_permissions.pop(external_id, None)
        self._events.permission_cleared(external_id, request_id)

    async def update_thread_state(
        self,
        external_id: str,
        action: str,
        *,
        snoozed_until: str | None = None,
    ) -> None:
        """Dispatch a T3 thread state update command (settle/snooze/visit/mark_unread)."""
        conn = self._require_connection()
        cmd_id = str(uuid.uuid4())
        if action == "settle":
            cmd: dict[str, Any] = {
                "type": "thread.settle",
                "commandId": cmd_id,
                "threadId": external_id,
            }
        elif action == "unsettle":
            cmd = {
                "type": "thread.unsettle",
                "commandId": cmd_id,
                "threadId": external_id,
                "reason": "user",
            }
        elif action == "snooze":
            if snoozed_until is not None and snoozed_until.strip():
                text = snoozed_until.strip()
                if text.endswith("Z"):
                    text = text[:-1] + "+00:00"
                try:
                    parsed = datetime.datetime.fromisoformat(text)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid snoozed_until ISO timestamp: {snoozed_until!r}"
                    ) from exc
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=datetime.timezone.utc)
                until_iso = (
                    parsed.astimezone(datetime.timezone.utc)
                    .isoformat(timespec="milliseconds")
                    .replace("+00:00", "Z")
                )
            else:
                until_dt = datetime.datetime.now(
                    datetime.timezone.utc
                ) + datetime.timedelta(days=3650)
                until_iso = until_dt.isoformat(timespec="milliseconds").replace(
                    "+00:00", "Z"
                )
            cmd = {
                "type": "thread.snooze",
                "commandId": cmd_id,
                "threadId": external_id,
                "snoozedUntil": until_iso,
            }
        elif action == "unsnooze":
            cmd = {
                "type": "thread.unsnooze",
                "commandId": cmd_id,
                "threadId": external_id,
                "reason": "user",
            }
        elif action == "visit":
            # `pinnedAt` is hijacked as manualReadAt. T3's `thread.pin` preserves an existing
            # `pinnedAt` if already pinned, so unpin first to refresh `pinnedAt` past the
            # latest completed run.
            if (self._threads.get(external_id) or {}).get("pinnedAt"):
                await conn.request(
                    "orchestration.dispatchCommand",
                    {
                        "type": "thread.unpin",
                        "commandId": str(uuid.uuid4()),
                        "threadId": external_id,
                    },
                )
            cmd = {
                "type": "thread.pin",
                "commandId": cmd_id,
                "threadId": external_id,
            }
        elif action == "mark_unread":
            cmd = {
                "type": "thread.unpin",
                "commandId": cmd_id,
                "threadId": external_id,
            }
        else:
            raise ValueError(
                f"Unsupported T3 thread state action {action!r}; "
                "expected settle|unsettle|snooze|unsnooze|visit|mark_unread"
            )
        await conn.request("orchestration.dispatchCommand", cmd)

    def _read_environment_id(self) -> str | None:
        if self._environment_id:
            return self._environment_id
        env_file = (self._t3_home or default_t3_home()) / "userdata" / "environment-id"
        try:
            raw = env_file.read_text(encoding="utf-8").strip()
            if raw:
                self._environment_id = raw
                return raw
        except OSError:
            pass
        return None

    def open_url(self, external_id: str) -> str:
        env_id = self._read_environment_id()
        if env_id:
            return f"t3code://threads/{quote(env_id, safe='')}/{quote(external_id, safe='')}"
        if self._endpoint is not None:
            return f"{self._endpoint.origin}/threads/{quote(external_id, safe='')}"
        return f"t3code://threads/{quote(external_id, safe='')}"

    def _match_project_id(self, resolved_dir: str) -> str | None:
        norm_dir = _normalize_project_path(resolved_dir)
        if not norm_dir:
            return None
        best_id: str | None = None
        best_len = -1
        for pid, proj in self._projects.items():
            norm_root = _normalize_project_path(str(proj.get("workspaceRoot") or ""))
            if not norm_root:
                continue
            prefix = norm_root if norm_root.endswith("/") else norm_root + "/"
            if norm_dir == norm_root or norm_dir.startswith(prefix):
                if len(norm_root) > best_len:
                    best_id = pid
                    best_len = len(norm_root)
        return best_id

    async def _fetch_provider_catalog(self, conn: T3Connection) -> None:
        try:
            cfg = await asyncio.wait_for(
                conn.request("server.getConfig", {}), timeout=5.0
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("T3 server.getConfig unavailable: %s", exc)
            self._providers = []
            return
        if isinstance(cfg, dict):
            env = cfg.get("environment")
            if isinstance(env, dict):
                env_id = env.get("environmentId")
                if isinstance(env_id, str) and env_id.strip():
                    self._environment_id = env_id.strip()
        self._providers = _extract_providers_from_config(cfg)

    def _emit_catalog(self) -> None:
        callback = getattr(self._events, "catalog_updated", None)
        if callback is None:
            return
        projects: list[dict[str, str]] = []
        for pid, proj in self._projects.items():
            root = str(proj.get("workspaceRoot") or "")
            if not root:
                continue
            title = str(proj.get("title") or Path(root).name or pid)
            projects.append({"id": pid, "title": title, "workspaceRoot": root})
        # Put real projects first alphabetically, with "No project" / scratch last.
        projects.sort(
            key=lambda p: (
                p["title"].lower() == "no project"
                or "/scratch" in p["workspaceRoot"].replace("\\", "/").lower(),
                p["title"].lower(),
            )
        )
        callback(
            {
                "name": self.name,
                "label": "T3 Code",
                "providers": self._providers,
                "projects": projects,
            }
        )

    def _default_model_selection(self, project_id: str) -> dict[str, Any] | None:
        proj = self._projects.get(project_id) or {}
        if isinstance(proj.get("defaultModelSelection"), dict):
            return proj["defaultModelSelection"]
        for thread in self._threads.values():
            if thread.get("projectId") == project_id and isinstance(
                thread.get("modelSelection"), dict
            ):
                return thread["modelSelection"]
        for thread in self._threads.values():
            if isinstance(thread.get("modelSelection"), dict):
                return thread["modelSelection"]
        return None


_EFFORT_OPTION_IDS = frozenset(
    {"reasoningEffort", "effort", "thought_level", "reasoning_effort"}
)


def _extract_effort_descriptor(
    descriptors: Any,
) -> dict[str, Any] | None:
    if not isinstance(descriptors, list):
        return None
    chosen: dict[str, Any] | None = None
    for desc in descriptors:
        if not isinstance(desc, dict):
            continue
        opt_id = str(desc.get("id") or "")
        options = desc.get("options")
        if not isinstance(options, list) or not options:
            continue
        if opt_id in _EFFORT_OPTION_IDS:
            chosen = desc
            break
        label_lower = str(desc.get("label") or "").lower()
        if chosen is None and any(
            kw in label_lower for kw in ("reason", "think", "effort")
        ):
            chosen = desc
    if chosen is None:
        return None

    values: list[dict[str, Any]] = []
    default_value = ""
    for opt in chosen.get("options") or []:
        if not isinstance(opt, dict):
            continue
        val_id = str(opt.get("id") or "")
        if not val_id:
            continue
        entry: dict[str, Any] = {
            "id": val_id,
            "label": str(opt.get("label") or val_id),
        }
        if opt.get("isDefault"):
            entry["isDefault"] = True
            if not default_value:
                default_value = val_id
        values.append(entry)
    if not values:
        return None
    current = str(chosen.get("currentValue") or "")
    if current and any(v["id"] == current for v in values):
        default_value = current
    if not default_value:
        default_value = values[0]["id"]
    return {
        "id": str(chosen.get("id") or ""),
        "label": str(chosen.get("label") or "Effort"),
        "defaultValue": default_value,
        "values": values,
    }


def _extract_providers_from_config(cfg: Any) -> list[dict[str, Any]]:
    if not isinstance(cfg, dict):
        return []
    raw_providers = cfg.get("providers")
    if not isinstance(raw_providers, list):
        return []
    result: list[dict[str, Any]] = []
    for prov in raw_providers:
        if not isinstance(prov, dict) or not prov.get("enabled"):
            continue
        instance_id = str(prov.get("instanceId") or prov.get("provider") or "")
        if not instance_id:
            continue
        models: list[dict[str, Any]] = []
        for model in prov.get("models") or []:
            if not isinstance(model, dict):
                continue
            slug = str(model.get("slug") or model.get("id") or "")
            if not slug:
                continue
            caps = model.get("capabilities")
            descs = caps.get("optionDescriptors") if isinstance(caps, dict) else None
            models.append(
                {
                    "slug": slug,
                    "name": str(model.get("name") or slug),
                    "effort": _extract_effort_descriptor(descs),
                }
            )
        if not models:
            continue
        result.append(
            {
                "id": instance_id,
                "name": str(prov.get("displayName") or instance_id),
                "driver": str(prov.get("driver") or instance_id),
                "status": str(prov.get("status") or "ready"),
                "models": models,
            }
        )
    return result


def _normalize_model_selection(selection: dict[str, Any]) -> dict[str, Any]:
    instance_id = selection.get("instanceId")
    model = selection.get("model")
    if not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError("model_selection.instanceId must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model_selection.model must be a non-empty string")
    out: dict[str, Any] = {
        "instanceId": instance_id.strip(),
        "model": model.strip(),
    }
    raw_options = selection.get("options")
    if isinstance(raw_options, list) and raw_options:
        cleaned: list[dict[str, str]] = []
        for entry in raw_options:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("id"), str)
                and entry["id"].strip()
                and isinstance(entry.get("value"), str)
                and entry["value"].strip()
            ):
                cleaned.append(
                    {"id": entry["id"].strip(), "value": entry["value"].strip()}
                )
        if cleaned:
            out["options"] = cleaned
    return out

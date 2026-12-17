"""Abstract interface between vii and external/owned agent harnesses."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from sivkit.storage.base_store import Store

# Session states exposed to frontends.
IDLE = "idle"
RUNNING = "running"
INPUT_NEEDED = "inputNeeded"
ERROR = "error"

# Turn completion outcomes.
COMPLETE = "complete"
CANCELLED = "cancelled"


@dataclass(frozen=True)
class BackendCapabilities:
    can_prompt: bool = True
    can_cancel: bool = True
    can_approve: bool = True
    has_history: bool = False


@dataclass(frozen=True)
class SessionInfo:
    external_id: str
    title: str
    status: str
    provider: str
    working_directory: str
    modified_at: str
    capabilities: BackendCapabilities | None = None
    pinned: bool = False
    settled: bool = False
    snoozed: bool = False
    unread: bool = False
    is_subagent: bool = False


@dataclass(frozen=True)
class PermissionInfo:
    external_session_id: str
    request_id: str
    action_summary: str
    created_at: str = ""


class AgentEvents(Protocol):
    """Callbacks invoked by a backend on the asyncio event loop."""

    def connection_changed(self, connected: bool) -> None: ...

    def sessions_listed(self, sessions: list[SessionInfo]) -> None: ...

    def session_changed(self, session: SessionInfo) -> None: ...

    def session_removed(self, external_id: str) -> None: ...

    def turn_started(self, external_id: str, turn_id: str) -> None: ...

    def reply_text(self, external_id: str, turn_id: str, text: str) -> None: ...

    def turn_ended(self, external_id: str, turn_id: str, how: str) -> None: ...

    def permission_requested(self, permission: PermissionInfo) -> None: ...

    def permission_cleared(self, external_session_id: str, request_id: str) -> None: ...

    def catalog_updated(self, catalog: dict[str, Any]) -> None: ...


Unsubscribe = Callable[[], Awaitable[None]]


class AgentBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    async def run(self) -> None: ...

    async def create_session(
        self,
        working_directory: Path,
        *,
        model_selection: dict[str, Any] | None = None,
    ) -> str: ...

    async def send_prompt(
        self,
        external_id: str,
        text: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
    ) -> str: ...

    async def cancel_turn(
        self, external_id: str, turn_id: str | None = None
    ) -> None: ...

    async def resolve_permission(
        self,
        external_id: str,
        request_id: str,
        approved: bool,
        note: str = "",
    ) -> None: ...

    async def open_session_store(
        self,
        external_id: str,
        store: Store,
        *,
        max_tool_result_chars: int | None = None,
    ) -> Unsubscribe:
        """Atomically subscribe and hydrate a per-session trajectory store.

        Contract for backends with ``capabilities.has_history is True``:
        - Subscribe to live updates before (or atomically with) snapshotting
          initial history, buffering and replaying any deltas that arrive
          during hydration so no events are lost or overwritten.
        - Re-subscribe and rehydrate ``store`` after upstream reconnects while
          the handle remains open.
        - ``await unsubscribe()`` is idempotent and guarantees no further
          writes to ``store`` occur after it returns.
        - When ``max_tool_result_chars`` is set, truncate oversized
          ``ToolResult.text`` values written to ``store`` (for phone sync).
        """
        ...

    def open_url(self, external_id: str) -> str: ...

"""Abstract interface between vii and external/owned agent harnesses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Session states exposed to frontends.
IDLE = "idle"
RUNNING = "running"
INPUT_NEEDED = "inputNeeded"
ERROR = "error"

# Turn completion outcomes.
COMPLETE = "complete"
CANCELLED = "cancelled"


@dataclass(frozen=True)
class SessionInfo:
    external_id: str
    title: str
    status: str
    provider: str
    working_directory: str
    modified_at: str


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


class AgentBackend(Protocol):
    name: str

    async def run(self) -> None: ...

    async def create_session(self, working_directory: Path) -> str: ...

    async def send_prompt(self, external_id: str, text: str) -> str: ...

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

    def open_url(self, external_id: str) -> str: ...

"""Flat relational sivkit entities for per-session agent chat trajectories."""

from __future__ import annotations

from typing import TypedDict

import attrs
from sivkit.libs.model import Entity, entity_type

ScalarMetric = int | float | str | bool | None


class MediaRef(TypedDict):
    """Inline media metadata value object (no base64 in deltas)."""

    hash: str | None
    path: str
    mime: str
    width: int | None
    height: int | None
    byte_size: int | None


@entity_type
class Request(Entity):
    """Top-level user/client request lifecycle within a session."""

    status: str = "pending"  # pending | running | done | failed | cancelled
    cancel_requested: bool = False
    error: str | None = None
    external_id: str | None = None
    created_at: str = ""


@entity_type
class Run(Entity):
    """One model/agent execution run (optionally linked to a Request or parent ToolCall)."""

    request_id: str | None = None
    parent_tool_call_id: str | None = None
    mode: str | None = None
    agent: str = ""
    model: str | None = None
    status: str = "running"
    # Flat scalar map only (max depth 2 within sivkit's 3-level comparison limit).
    metrics: dict[str, ScalarMetric] | None = None
    created_at: str = ""


@entity_type
class Message(Entity):
    """Single text or reasoning message; top-level `text` supports text_append streaming."""

    run_id: str = ""
    seq: int = 0
    role: str = "assistant"  # system | user | assistant
    kind: str = "text"  # text | reasoning
    text: str = ""
    attachments: list[MediaRef] = attrs.field(factory=list)
    status: str = "complete"  # streaming | complete | cancelled | error
    external_id: str | None = None
    created_at: str = ""


@entity_type
class ToolCall(Entity):
    """Tool invocation emitted during a Run.

    `arguments` is stored as a JSON-encoded string (e.g. `"{}"`) so arbitrarily
    nested tool arguments never violate sivkit's 3-level object comparison limit.
    """

    run_id: str = ""
    seq: int = 0
    call_id: str = ""
    name: str = ""
    arguments: str = "{}"
    executor: str = "external"  # server | client | external
    status: str = (
        "pending"  # pending | awaiting_approval | running | complete | error | denied
    )
    created_at: str = ""


@entity_type
class ToolResult(Entity):
    """Output returned for a ToolCall."""

    run_id: str = ""
    seq: int = 0
    call_id: str = ""
    is_error: bool = False
    text: str = ""
    attachments: list[MediaRef] = attrs.field(factory=list)
    created_at: str = ""


@entity_type
class Review(Entity):
    """Human/supervisor evaluation attached to any trajectory entity by target_id."""

    target_id: str = ""
    verdict: str = "pending"  # pending | pass | correct | error
    correction: str | None = None
    reward: float | None = None
    created_at: str = ""

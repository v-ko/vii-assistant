"""Synced entities for the agent session roster and pending permissions.

Desktop (`vii`) is the single writer for `AgentSession` and `PermissionRequest`.
Imperative client actions (`send_prompt`, `cancel_turn`, `resolve_permission`,
`create_session`) use the thin JSON-RPC channel instead of store entities.
"""

from __future__ import annotations

from sivkit import Entity, entity_type


@entity_type
class AgentSession(Entity):
    backend: str = ""
    external_id: str = ""
    title: str = ""
    status: str = "idle"
    provider: str = ""
    working_directory: str = ""
    modified_at: str = ""
    last_message: str = ""
    can_prompt: bool = True
    can_cancel: bool = True
    can_approve: bool = True
    has_history: bool = False
    pinned: bool = False
    settled: bool = False
    snoozed: bool = False
    unread: bool = False
    is_subagent: bool = False


@entity_type
class PermissionRequest(Entity):
    session_id: str = ""
    request_id: str = ""
    action_summary: str = ""
    status: str = "pending"
    created_at: str = ""


AGENT_SETTINGS_ID = "agent-settings"


@entity_type
class AgentSettings(Entity):
    """Synced agent catalog (harnesses/models/efforts/projects) and shared new-chat defaults.

    Desktop (`vii`) is the sole writer; clients update defaults via `create_session` or
    `set_agent_defaults` RPCs. Nested catalog data is JSON-encoded to stay flat within
    sivkit's 3-level delta comparison limit.
    """

    id: str = AGENT_SETTINGS_ID
    default_backend: str = ""
    default_provider: str = ""
    default_model: str = ""
    default_effort_option_id: str = ""
    default_effort: str = ""
    default_workspace: str = ""
    catalog_json: str = "{}"


@entity_type
class VoiceReply(Entity):
    """Synced spoken reply produced via the `vii_voice_reply` MCP tool.

    Desktop (`vii`) is the sole writer; phone clients read cached audio blobs over
    `/ws/blobs` using `audio_path` and report playback/interruption via `/ws/agent-rpc`.
    """

    session_id: str = ""
    summary: str = ""
    speech: str = ""
    audio_path: str = ""
    audio_mime: str = ""
    sample_rate: int = 24000
    duration_ms: int = 0
    word_timings_json: str = "[]"
    chunks_json: str = "[]"
    status: str = "ready"
    heard_char_offset: int = 0
    played: bool = False
    created_at: str = ""

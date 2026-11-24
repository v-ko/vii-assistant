"""Synced entities for the phone control plane and agent sessions.

Single-owner write rules:
- Desktop (`vii`) owns `AgentSession` and `PermissionRequest`.
- Phone owns `PhoneCommand` and `PermissionDecision`.
"""

from __future__ import annotations

from sivkit import Entity, entity_type

PHONE_COMMAND_ID = "phone-command"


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


@entity_type
class PermissionRequest(Entity):
    session_id: str = ""
    request_id: str = ""
    action_summary: str = ""
    status: str = "pending"
    created_at: str = ""


@entity_type
class PhoneCommand(Entity):
    id: str = PHONE_COMMAND_ID
    seq: int = 0
    session_id: str = ""
    kind: str = ""  # "prompt" | "cancel"
    text: str = ""


@entity_type
class PermissionDecision(Entity):
    permission_id: str = ""
    decision: str = ""  # "approve" | "deny"
    note: str = ""

"""Pure mapping from T3 Code orchestration V2 payloads to Vii SessionInfo & trajectory entities."""

from __future__ import annotations

import datetime
import json
from typing import Any

from sivkit.libs.model import Entity, dump_to_dict
from sivkit.storage.base_store import Store

from assistant.agents.backend import (
    ERROR,
    IDLE,
    INPUT_NEEDED,
    RUNNING,
    BackendCapabilities,
    PermissionInfo,
    SessionInfo,
)
from assistant.model.trajectory import (
    MediaRef,
    Message,
    Request,
    Run,
    ToolCall,
    ToolResult,
)

T3_CAPABILITIES = BackendCapabilities(
    can_prompt=True,
    can_cancel=True,
    can_approve=True,
    has_history=True,
)

_RUNNING_STATUSES = {"running", "starting", "preparing", "queued"}
_TOOL_ITEM_TYPES = {
    "command_execution",
    "dynamic_tool",
    "mcp_tool_call",
    "tool_call",
    "file_change",
    "file_search",
    "web_search",
    "subagent",
}


def is_active_t3_thread(thread: dict[str, Any]) -> bool:
    """Return True for non-archived, non-deleted T3 threads."""
    return thread.get("archivedAt") is None and thread.get("deletedAt") is None


def map_thread_status(thread: dict[str, Any]) -> str:
    if thread.get("pendingRuntimeRequest"):
        return INPUT_NEEDED
    raw = str(thread.get("status") or "idle").lower()
    if raw in _RUNNING_STATUSES:
        return RUNNING
    if raw == "waiting":
        return INPUT_NEEDED
    if raw == "failed":
        return ERROR
    return IDLE


def _parse_iso_dt(raw: Any) -> datetime.datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def _is_thread_unread(
    thread: dict[str, Any], *, status: str, settled: bool, snoozed: bool
) -> bool:
    """Derive manual Read/Unread from T3's `pinnedAt` timestamp (hijacked as manualReadAt)."""
    if settled or snoozed or status in (RUNNING, INPUT_NEEDED):
        return False
    completed_dt = _parse_iso_dt(thread.get("latestRunCompletedAt"))
    if completed_dt is None:
        return False
    pinned_dt = _parse_iso_dt(thread.get("pinnedAt"))
    if pinned_dt is None:
        return True
    return completed_dt > pinned_dt


def map_session_info(
    thread: dict[str, Any], project_roots: dict[str, str]
) -> SessionInfo:
    model_sel = thread.get("modelSelection") or {}
    provider = str(
        thread.get("providerInstanceId") or model_sel.get("instanceId") or ""
    )
    work_dir = str(
        thread.get("worktreePath")
        or project_roots.get(str(thread.get("projectId") or ""), "")
    )
    status = map_thread_status(thread)
    settled = bool(thread.get("settled") or thread.get("settledAt"))
    snoozed = bool(thread.get("snoozed") or thread.get("snoozedUntil"))
    return SessionInfo(
        external_id=str(thread["id"]),
        title=str(thread.get("title") or "New thread"),
        status=status,
        provider=provider,
        working_directory=work_dir,
        modified_at=str(thread.get("updatedAt") or thread.get("createdAt") or ""),
        capabilities=T3_CAPABILITIES,
        # `pinnedAt` is hijacked as manualReadAt so T3 threads stay read/unread-synced with TriageTree.
        pinned=False,
        settled=settled,
        snoozed=snoozed,
        unread=_is_thread_unread(
            thread, status=status, settled=settled, snoozed=snoozed
        ),
        is_subagent=bool(
            thread.get("parentThreadId")
            or thread.get("relationshipToParent") == "subagent"
        ),
    )


def map_pending_permission(
    thread_id: str, runtime_request: dict[str, Any] | None
) -> PermissionInfo | None:
    if not isinstance(runtime_request, dict):
        return None
    req_id = runtime_request.get("id") or runtime_request.get("requestId")
    if not req_id:
        return None
    status = str(runtime_request.get("status") or "pending").lower()
    if status not in ("pending", "waiting", "open", ""):
        return None
    summary = (
        runtime_request.get("title")
        or runtime_request.get("summary")
        or runtime_request.get("message")
        or runtime_request.get("toolName")
        or runtime_request.get("kind")
        or "Permission requested"
    )
    return PermissionInfo(
        external_session_id=thread_id,
        request_id=str(req_id),
        action_summary=str(summary),
        created_at=str(runtime_request.get("createdAt") or ""),
    )


def _map_run_status(run: dict[str, Any]) -> str:
    val = str(run.get("status") or "running").lower()
    if val in ("completed", "done"):
        return "done"
    if val in ("failed", "error"):
        return "failed"
    if val in ("interrupted", "cancelled", "canceled", "rolled_back"):
        return "cancelled"
    if val in ("queued", "pending", "preparing"):
        return "pending"
    if val == "starting" and not run.get("startedAt"):
        return "pending"
    return "running"


def _map_message_status(item: dict[str, Any]) -> str:
    if item.get("streaming") is True:
        return "streaming"
    val = str(item.get("status") or "complete").lower()
    if val in ("running", "streaming", "in_progress"):
        return "streaming"
    if val in ("failed", "error"):
        return "error"
    if val in ("interrupted", "cancelled", "canceled", "rolled_back"):
        return "cancelled"
    return "complete"


def _map_tool_status(item: dict[str, Any]) -> str:
    val = str(item.get("status") or "pending").lower()
    if val in ("completed", "done", "complete"):
        return "complete"
    if val in ("failed", "error"):
        return "error"
    if val in ("denied", "declined", "rejected"):
        return "denied"
    if val in ("awaiting_approval", "waiting"):
        return "awaiting_approval"
    if val in ("running", "in_progress"):
        return "running"
    return "pending"


def _map_attachments(raw: Any) -> list[MediaRef]:
    if not isinstance(raw, list):
        return []
    out: list[MediaRef] = []
    for att in raw:
        if not isinstance(att, dict):
            continue
        raw_path = att.get("path")
        if isinstance(raw_path, str) and raw_path:
            mapped_path = raw_path
        elif isinstance(att.get("id"), str) and att["id"]:
            mapped_path = f"t3:{att['id']}"
        else:
            mapped_path = str(att.get("name") or "")
        out.append(
            {
                "hash": att.get("hash") if isinstance(att.get("hash"), str) else None,
                "path": mapped_path,
                "mime": str(
                    att.get("mimeType") or att.get("mime") or "application/octet-stream"
                ),
                "width": (
                    att.get("width") if isinstance(att.get("width"), int) else None
                ),
                "height": (
                    att.get("height") if isinstance(att.get("height"), int) else None
                ),
                "byte_size": (
                    att.get("sizeBytes")
                    if isinstance(att.get("sizeBytes"), int)
                    else (
                        att.get("byte_size")
                        if isinstance(att.get("byte_size"), int)
                        else None
                    )
                ),
            }
        )
    return out


def _truncate(text: str, limit: int | None) -> str:
    if limit is None:
        return text
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    suffix = f"\n… [truncated {len(text) - limit} chars]"
    if len(suffix) >= limit:
        return "…" if limit == 1 else text[: limit - 1] + "…"
    return text[: limit - len(suffix)] + suffix


def _tool_name(item: dict[str, Any]) -> str:
    return str(
        item.get("toolName")
        or item.get("name")
        or item.get("type")
        or item.get("title")
        or "tool"
    )


def _tool_args_json(item: dict[str, Any]) -> str:
    """Serialize tool call input/arguments into a guaranteed-valid JSON string."""
    item_type = str(item.get("type") or "")
    if "input" in item and item["input"] is not None:
        raw = item["input"]
        if isinstance(raw, str):
            raw = (
                {"command": raw} if item_type == "command_execution" else {"input": raw}
            )
    elif "arguments" in item and item["arguments"] is not None:
        raw = item["arguments"]
        if isinstance(raw, str):
            try:
                json.loads(raw)
                return raw
            except ValueError:
                raw = {"arguments": raw}
    elif "fileName" in item:
        raw = {"fileName": item["fileName"]}
    elif "pattern" in item:
        raw = {"pattern": item["pattern"]}
    elif "prompt" in item:
        raw = {"prompt": item["prompt"], "driver": item.get("driver")}
    else:
        raw = {}
    try:
        return json.dumps(raw, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return json.dumps(str(raw), ensure_ascii=False)


def _tool_result_text(item: dict[str, Any]) -> str | None:
    for key in ("output", "result", "error", "summary"):
        val = item.get(key)
        if val is not None and val != "":
            return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
    if item.get("exitCode") is not None:
        return f"exitCode={item['exitCode']}"
    if item.get("fileName") and item.get("status") == "completed":
        return f"Updated {item['fileName']}"
    if item.get("status") in ("completed", "failed", "interrupted"):
        return str(item.get("title") or item.get("status"))
    return None


def _collect_ordered_items(
    projection: dict[str, Any],
) -> tuple[list[tuple[int, dict[str, Any]]], set[str]]:
    """Build a stable ordered timeline from T3's authoritative `visibleTurnItems`.

    When `visibleTurnItems` is present in the projection, raw `turnItems` that T3
    excluded (e.g. rolled-back or superseded items) are NOT appended, and their
    `messageId`s are returned in `excluded_message_ids` so the standalone `messages`
    fallback cannot resurrect them.
    """
    raw_turn_items = [
        it for it in (projection.get("turnItems") or []) if isinstance(it, dict)
    ]
    if "visibleTurnItems" in projection and isinstance(
        projection.get("visibleTurnItems"), list
    ):
        visible = projection["visibleTurnItems"]
        by_id: dict[str, tuple[int, dict[str, Any]]] = {}
        for idx, entry in enumerate(visible):
            if not isinstance(entry, dict):
                continue
            item = entry.get("item")
            if not isinstance(item, dict):
                continue
            pos = entry.get("position")
            seq = int(pos) if isinstance(pos, int) else idx
            item_id = str(
                item.get("id") or entry.get("sourceItemId") or f"visible-{idx}"
            )
            by_id[item_id] = (seq, item)
        excluded_msg_ids = {
            str(it["messageId"])
            for it in raw_turn_items
            if it.get("messageId") and str(it.get("id") or "") not in by_id
        }
        ordered = sorted(
            by_id.values(), key=lambda pair: (pair[0], str(pair[1].get("id") or ""))
        )
        return ordered, excluded_msg_ids

    raw_turn_items.sort(
        key=lambda it: (int(it.get("ordinal") or 0), str(it.get("id") or ""))
    )
    ordered = [
        (int(item.get("ordinal") if item.get("ordinal") is not None else idx), item)
        for idx, item in enumerate(raw_turn_items)
    ]
    return ordered, set()


def map_projection_to_entities(
    projection: dict[str, Any],
    *,
    max_tool_result_chars: int | None = None,
) -> list[Entity]:
    """Convert a T3 `subscribeThread` projection dict into flat Vii trajectory entities."""
    entities: list[Entity] = []
    thread = projection.get("thread") or {}
    interaction_mode = thread.get("interactionMode")
    interaction_mode_str = (
        str(interaction_mode) if interaction_mode is not None else None
    )

    for run in projection.get("runs") or []:
        if not isinstance(run, dict) or not run.get("id"):
            continue
        run_id = str(run["id"])
        req_id = f"req:{run_id}"
        status = _map_run_status(run)
        model_sel = run.get("modelSelection") or {}
        created_at = str(run.get("requestedAt") or run.get("startedAt") or "")
        entities.append(
            Request(
                id=req_id,
                status=status,
                cancel_requested=bool(run.get("stopRequested")),
                error=str(run["error"]) if run.get("error") else None,
                external_id=run_id,
                created_at=created_at,
            )
        )
        entities.append(
            Run(
                id=run_id,
                request_id=req_id,
                parent_tool_call_id=None,
                mode=interaction_mode_str,
                agent=str(
                    run.get("providerInstanceId") or model_sel.get("instanceId") or ""
                ),
                model=str(model_sel["model"]) if model_sel.get("model") else None,
                status=status,
                metrics=None,
                created_at=str(run.get("startedAt") or created_at),
            )
        )

    ordered_items, excluded_message_ids = _collect_ordered_items(projection)
    seen_message_ids: set[str] = set(excluded_message_ids)
    max_seq = -1

    for idx, (seq, item) in enumerate(ordered_items):
        if seq > max_seq:
            max_seq = seq
        item_id = str(item.get("id") or f"item-{idx}")
        item_type = str(item.get("type") or "")
        run_id = str(item.get("runId") or "")
        created_at = str(item.get("startedAt") or item.get("updatedAt") or "")
        msg_id = str(item["messageId"]) if item.get("messageId") else None

        if item_type == "user_message":
            if msg_id:
                seen_message_ids.add(msg_id)
            entities.append(
                Message(
                    id=item_id,
                    run_id=run_id,
                    seq=seq,
                    role="user",
                    kind="text",
                    text=str(item.get("text") or ""),
                    attachments=_map_attachments(item.get("attachments")),
                    status=_map_message_status(item),
                    external_id=msg_id,
                    created_at=created_at,
                )
            )
        elif item_type == "assistant_message":
            if msg_id:
                seen_message_ids.add(msg_id)
            entities.append(
                Message(
                    id=item_id,
                    run_id=run_id,
                    seq=seq,
                    role="assistant",
                    kind="text",
                    text=str(item.get("text") or ""),
                    attachments=[],
                    status=_map_message_status(item),
                    external_id=msg_id,
                    created_at=created_at,
                )
            )
        elif item_type == "reasoning":
            entities.append(
                Message(
                    id=item_id,
                    run_id=run_id,
                    seq=seq,
                    role="assistant",
                    kind="reasoning",
                    text=str(item.get("text") or ""),
                    attachments=[],
                    status=_map_message_status(item),
                    external_id=None,
                    created_at=created_at,
                )
            )
        elif item_type in _TOOL_ITEM_TYPES:
            tc_status = _map_tool_status(item)
            entities.append(
                ToolCall(
                    id=f"tc:{item_id}",
                    run_id=run_id,
                    seq=seq,
                    call_id=item_id,
                    name=_tool_name(item),
                    arguments=_tool_args_json(item),
                    executor="external",
                    status=tc_status,
                    created_at=created_at,
                )
            )
            result_text = _tool_result_text(item)
            if result_text is not None:
                exit_code = item.get("exitCode")
                is_err = tc_status == "error" or (
                    exit_code is not None and exit_code != 0
                )
                entities.append(
                    ToolResult(
                        id=f"tr:{item_id}",
                        run_id=run_id,
                        seq=seq,
                        call_id=item_id,
                        is_error=is_err,
                        text=_truncate(result_text, max_tool_result_chars),
                        attachments=[],
                        created_at=str(
                            item.get("completedAt")
                            or item.get("updatedAt")
                            or created_at
                        ),
                    )
                )
        elif item_type == "error":
            failure = item.get("failure")
            err_msg = (
                str(failure.get("message"))
                if isinstance(failure, dict) and failure.get("message")
                else str(item.get("title") or item.get("message") or "Error")
            )
            entities.append(
                Message(
                    id=item_id,
                    run_id=run_id,
                    seq=seq,
                    role="assistant",
                    kind="text",
                    text=err_msg,
                    attachments=[],
                    status="error",
                    external_id=None,
                    created_at=created_at,
                )
            )

    # Include any standalone messages without a corresponding turnItem, deduplicated by messageId.
    next_seq = max_seq + 1
    for msg in projection.get("messages") or []:
        if not isinstance(msg, dict) or not msg.get("id"):
            continue
        mid = str(msg["id"])
        if mid in seen_message_ids:
            continue
        seen_message_ids.add(mid)
        entities.append(
            Message(
                id=mid,
                run_id=str(msg.get("runId") or ""),
                seq=next_seq,
                role=str(msg.get("role") or "assistant"),
                kind="text",
                text=str(msg.get("text") or ""),
                attachments=_map_attachments(msg.get("attachments")),
                status="streaming" if msg.get("streaming") else "complete",
                external_id=mid,
                created_at=str(msg.get("createdAt") or ""),
            )
        )
        next_seq += 1

    return entities


def reconcile_trajectory_store(store: Store, desired: list[Entity]) -> None:
    """Apply minimal creates/updates/deletes so `store` matches `desired`."""
    desired_by_id = {e.id: e for e in desired}
    for existing in list(store.find()):
        if existing.id not in desired_by_id:
            store.remove_one(existing)
    for entity in desired:
        existing = store.find_one(id=entity.id)
        if existing is None:
            store.insert_one(entity)
        elif dump_to_dict(existing) != dump_to_dict(entity):
            store.update_one(entity)

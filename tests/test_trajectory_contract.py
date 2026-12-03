"""Contract tests for Phase 1: Py<->TS trajectory parity, strict validation, and backend scoping."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from sivkit.libs.canonical_json import canonical_json
from sivkit.libs.model import dump_to_dict, load_from_dict
from sivkit.storage.in_memory_store import InMemoryStore

from assistant.actions.agents import (
    clear_backend_entities,
    permission_entity_id,
    session_entity_id,
    sync_sessions,
    upsert_permission,
)
from assistant.agents.backend import BackendCapabilities, PermissionInfo, SessionInfo
from assistant.agents.service import AgentSessionService
from assistant.model.agent_control import AgentSession, PermissionRequest
from assistant.model.trajectory import (
    MediaRef,
    Message,
    Request,
    Review,
    Run,
    ToolCall,
    ToolResult,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_python_ts_entity_contract_parity_and_strict_load():
    """Python and TypeScript twins match byte-for-byte on defaults, populated rows, and strict rejection."""
    bun = shutil.which("bun")
    if not bun:
        pytest.skip("bun is required to execute TypeScript twin parity check")

    # 1. Independently constructed default instances match canonical JSON bytes across Py and TS.
    py_defaults = [
        Request(id="req-def"),
        Run(id="run-def"),
        Message(id="msg-def"),
        ToolCall(id="tc-def"),
        ToolResult(id="tr-def"),
        Review(id="rev-def"),
        AgentSession(id="sess-def"),
    ]
    py_default_canon = [canonical_json(dump_to_dict(e)) for e in py_defaults]

    # 2. Populated instances (MediaRef, null optionals, JSON-string arguments, flat scalar metrics).
    media: MediaRef = {
        "hash": "sha256:abc123",
        "path": "blobs/shot.png",
        "mime": "image/png",
        "width": 1280,
        "height": 720,
        "byte_size": 42000,
    }
    py_populated = [
        Request(
            id="req-1",
            status="running",
            cancel_requested=False,
            error=None,
            external_id="t3-req-1",
            created_at="2026-11-28T10:00:00Z",
        ),
        Run(
            id="run-1",
            request_id="req-1",
            parent_tool_call_id=None,
            mode="default",
            agent="t3",
            model="gemini-4-neon",
            status="running",
            metrics={"input_tokens": 120, "cached": True},
            created_at="2026-11-28T10:00:01Z",
        ),
        Message(
            id="msg-1",
            run_id="run-1",
            seq=1,
            role="assistant",
            kind="text",
            text="Checking tests...",
            attachments=[media],
            status="streaming",
            external_id="t3-msg-1",
            created_at="2026-11-28T10:00:02Z",
        ),
        ToolCall(
            id="tc-1",
            run_id="run-1",
            seq=2,
            call_id="call-42",
            name="run_command",
            arguments=json.dumps({"cmd": "pytest", "nested": {"deep": {"ok": True}}}),
            executor="external",
            status="awaiting_approval",
            created_at="2026-11-28T10:00:03Z",
        ),
        ToolResult(
            id="tr-1",
            run_id="run-1",
            seq=3,
            call_id="call-42",
            is_error=False,
            text="3 passed",
            attachments=[],
            created_at="2026-11-28T10:00:04Z",
        ),
        Review(
            id="rev-1",
            target_id="msg-1",
            verdict="pass",
            correction=None,
            reward=1.0,
            created_at="2026-11-28T10:00:05Z",
        ),
        AgentSession(
            id="t3:th-1",
            backend="t3",
            external_id="th-1",
            title="Implement Phase 1",
            status="running",
            provider="antigravity",
            working_directory="/sync/projects/misli",
            modified_at="2026-11-28T10:00:05Z",
            last_message="Checking tests...",
            can_prompt=True,
            can_cancel=True,
            can_approve=True,
            has_history=True,
        ),
    ]
    py_pop_dicts = [dump_to_dict(e) for e in py_populated]
    py_pop_canon = [canonical_json(d) for d in py_pop_dicts]

    # Invalid row (missing required `status`, unknown `extra`) must fail in both languages.
    bad_run = dict(py_pop_dicts[1])
    del bad_run["status"]
    bad_run["extra"] = "nope"
    with pytest.raises(
        ValueError, match="missing=\\['status'\\].*unknown=\\['extra'\\]"
    ):
        load_from_dict(bad_run)

    ts_script = """
import { dumpToDict, loadFromDict } from "sivkit/model/Entity";
import { canonicalJson } from "sivkit/util/canonicalJson";
import { AgentSession } from "./web-app/src/phone/entities";
import { Message, Request, Review, Run, ToolCall, ToolResult } from "./web-app/src/shared/trajectory";

const { populated, badRun } = JSON.parse(await Bun.stdin.text());

const tsDefaults = [
  Request.create({ id: "req-def" }),
  Run.create({ id: "run-def" }),
  Message.create({ id: "msg-def" }),
  ToolCall.create({ id: "tc-def" }),
  ToolResult.create({ id: "tr-def" }),
  Review.create({ id: "rev-def" }),
  new AgentSession({ id: "sess-def" }),
];
const defaultCanon = tsDefaults.map((e) => canonicalJson(dumpToDict(e)));

const roundTripped = populated.map((d: any) => dumpToDict(loadFromDict(d)));
const popCanon = roundTripped.map((d: any) => canonicalJson(d));

let badRunRejected = false;
try {
  loadFromDict(badRun);
} catch {
  badRunRejected = true;
}

process.stdout.write(JSON.stringify({ defaultCanon, roundTripped, popCanon, badRunRejected }));
"""
    proc = subprocess.run(
        [bun, "-e", ts_script],
        input=json.dumps({"populated": py_pop_dicts, "badRun": bad_run}),
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        check=True,
    )
    res = json.loads(proc.stdout)

    assert res["defaultCanon"] == py_default_canon
    assert res["popCanon"] == py_pop_canon
    assert res["badRunRejected"] is True
    assert [
        canonical_json(dump_to_dict(load_from_dict(d))) for d in res["roundTripped"]
    ] == py_pop_canon


def test_backend_scoping_validation_and_capability_guards():
    """Per-backend sync/clear isolation, ':' backend-name rejection, and service capability guards."""
    store = InMemoryStore()
    t3_caps = BackendCapabilities(
        can_prompt=True, can_cancel=True, can_approve=True, has_history=True
    )
    readonly_caps = BackendCapabilities(
        can_prompt=False, can_cancel=False, can_approve=False, has_history=False
    )

    # 1. Backend names containing ':' are rejected so prefix scoping is unambiguous.
    with pytest.raises(ValueError, match="Invalid backend name"):
        session_entity_id("t3:dev", "s1")

    # 2. Populate two backends with sessions and pending permissions.
    sync_sessions(
        store,
        "t3",
        [
            SessionInfo(
                "t3-1",
                "T3 active",
                "idle",
                "antigravity",
                "/repo",
                "2026-11-28T10:00:00Z",
            ),
            SessionInfo(
                "t3-2", "T3 stale", "idle", "codex", "/repo", "2026-11-28T09:00:00Z"
            ),
        ],
        capabilities=t3_caps,
    )
    sync_sessions(
        store,
        "ahp",
        [
            SessionInfo(
                "ahp-1",
                "VS Code chat",
                "running",
                "copilotcli",
                "/repo",
                "2026-11-28T10:01:00Z",
            )
        ],
        capabilities=readonly_caps,
    )
    upsert_permission(store, "t3", PermissionInfo("t3-1", "p1", "Run tests"))
    upsert_permission(store, "t3", PermissionInfo("t3-2", "p2", "Old perm"))
    upsert_permission(store, "ahp", PermissionInfo("ahp-1", "p3", "Edit file"))

    t3_session = store.find_one(id=session_entity_id("t3", "t3-1"))
    ahp_session = store.find_one(id=session_entity_id("ahp", "ahp-1"))
    assert isinstance(t3_session, AgentSession) and t3_session.has_history is True
    assert isinstance(ahp_session, AgentSession) and ahp_session.can_prompt is False

    # 3. Re-syncing t3 removes stale t3-2 and its permission, leaving ahp intact.
    sync_sessions(
        store,
        "t3",
        [
            SessionInfo(
                "t3-1",
                "T3 active",
                "idle",
                "antigravity",
                "/repo",
                "2026-11-28T10:05:00Z",
            )
        ],
        capabilities=t3_caps,
    )
    assert store.find_one(id=session_entity_id("t3", "t3-2")) is None
    assert (
        store.find_one(id=permission_entity_id(session_entity_id("t3", "t3-2"), "p2"))
        is None
    )
    assert (
        store.find_one(id=permission_entity_id(session_entity_id("t3", "t3-1"), "p1"))
        is not None
    )
    assert store.find_one(id=session_entity_id("ahp", "ahp-1")) is not None
    assert (
        store.find_one(id=permission_entity_id(session_entity_id("ahp", "ahp-1"), "p3"))
        is not None
    )

    # 4. AgentSessionService rejects disabled capabilities and cross-backend commands.
    service = AgentSessionService(store=store)
    service.set_backend(SimpleNamespace(name="ahp", capabilities=readonly_caps))  # type: ignore[arg-type]
    with pytest.raises(PermissionError, match="prompts"):
        asyncio.run(service.send_prompt(session_entity_id("ahp", "ahp-1"), "hi"))
    with pytest.raises(KeyError, match=r"belongs to .*'t3'"):
        asyncio.run(service.send_prompt(session_entity_id("t3", "t3-1"), "hi"))

    # 5. Clearing ahp on disconnect leaves t3 sessions and permissions intact.
    clear_backend_entities(store, "ahp")
    assert store.find_one(id=session_entity_id("ahp", "ahp-1")) is None
    assert (
        store.find_one(id=permission_entity_id(session_entity_id("ahp", "ahp-1"), "p3"))
        is None
    )
    assert store.find_one(id=session_entity_id("t3", "t3-1")) is not None
    assert (
        store.find_one(id=permission_entity_id(session_entity_id("t3", "t3-1"), "p1"))
        is not None
    )
    assert [e for e in store.find() if isinstance(e, PermissionRequest)]

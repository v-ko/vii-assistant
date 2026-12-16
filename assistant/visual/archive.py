"""SivKit VCS-backed trajectory archive for visual assistant runs and reviews.

Each workflow session is stored on its own SivKit VCS branch using the flat
relational entities in ``assistant/model/trajectory.py`` (``Request``, ``Run``,
``Message``, ``ToolCall``, ``ToolResult``, ``Review``) and content-addressed
screenshots/crops in ``BlobStore`` (no base64 in deltas, per SivKit ADR 100).

Single-writer safety: all mutating VCS operations are serialized under a lock
with explicit ``branch`` targeting so CLI workflows and the live Agent Vision
inspector never clobber branch heads.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sivkit.storage.blob_store import BlobStore
from sivkit.storage.change import Change
from sivkit.storage.delta import Delta
from sivkit.storage.repository import EmptyRepositoryError, Repository
from sivkit.storage.sqlite_vcs_adapter import SqliteVcsAdapter
from sivkit.util import get_new_id

from assistant.model.trajectory import (
    MediaRef,
    Message,
    Request,
    Review,
    Run,
    ToolCall,
    ToolResult,
)

log = logging.getLogger(__name__)

DEFAULT_ARCHIVE_DIR = (
    Path.home() / ".local" / "share" / "vii-assistant" / "visual_trajectories"
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrajectoryArchive:
    """Single-writer SivKit VCS + BlobStore archive for visual trajectories."""

    def __init__(self, root_dir: str | Path = DEFAULT_ARCHIVE_DIR) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "trajectories.db"
        self.blobs_dir = self.root_dir / "blobs"
        self.blob_store = BlobStore(self.blobs_dir)
        self._lock = threading.RLock()

        self._adapter = SqliteVcsAdapter(self.db_path)
        try:
            self._repo = Repository.open(self._adapter, branch_name="main")
        except EmptyRepositoryError:
            self._repo = Repository.create(self._adapter, branch_name="main")

    def close(self) -> None:
        with self._lock:
            self._repo.close()

    def save_blob(
        self,
        data: bytes,
        *,
        ext: str = "png",
        mime: str = "image/png",
        width: int | None = None,
        height: int | None = None,
    ) -> MediaRef:
        rel_path = self.blob_store.add(data, ext)
        digest = hashlib.sha256(data).hexdigest()
        return MediaRef(
            hash=digest,
            path=rel_path,
            mime=mime,
            width=width,
            height=height,
            byte_size=len(data),
        )

    def resolve_blob_path(self, rel_path: str) -> Path | None:
        return self.blob_store.get_path(rel_path)

    def start_run_branch(
        self,
        *,
        workflow: str,
        model: str,
        agent: str = "vii-visual",
        mode: str = "visual",
        external_id: str | None = None,
    ) -> tuple[str, str, str]:
        """Create a new VCS branch and initial Request + Run entities.

        Returns ``(branch_name, request_id, run_id)``.
        """
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        short = get_new_id()[:8]
        branch_name = f"run/{workflow}/{ts}_{short}"

        with self._lock:
            self._repo.create_branch(branch_name, from_commit_id=None)
            self._repo.checkout(branch_name)

            now = _utc_iso()
            req = Request(
                id=get_new_id(),
                status="running",
                external_id=external_id,
                created_at=now,
            )
            run = Run(
                id=get_new_id(),
                request_id=req.id,
                mode=mode,
                agent=agent,
                model=model,
                status="running",
                created_at=now,
            )
            delta = Delta()
            delta.add_change(Change.create(req))
            delta.add_change(Change.create(run))
            self._repo.commit(delta, message=f"start {workflow} ({model})")
            return branch_name, req.id, run.id

    def record_step(
        self,
        branch_name: str,
        *,
        run_id: str,
        seq: int,
        step_name: str,
        prompt_text: str = "",
        response_text: str = "",
        tool_arguments: dict[str, Any] | None = None,
        result_text: str = "",
        is_error: bool = False,
        input_attachments: list[MediaRef] | None = None,
        output_attachments: list[MediaRef] | None = None,
    ) -> dict[str, str]:
        """Commit one visual workflow step (prompt Message, ToolCall, ToolResult, reply Message)."""
        with self._lock:
            self._repo.checkout(branch_name)
            now = _utc_iso()
            delta = Delta()
            ids: dict[str, str] = {}

            if prompt_text or input_attachments:
                user_msg = Message(
                    id=get_new_id(),
                    run_id=run_id,
                    seq=seq * 10 + 1,
                    role="user",
                    kind="text",
                    text=prompt_text,
                    attachments=list(input_attachments or []),
                    status="complete",
                    created_at=now,
                )
                delta.add_change(Change.create(user_msg))
                ids["prompt_message_id"] = user_msg.id

            call_id = get_new_id()
            tc = ToolCall(
                id=get_new_id(),
                run_id=run_id,
                seq=seq * 10 + 2,
                call_id=call_id,
                name=step_name,
                arguments=json.dumps(tool_arguments or {}, sort_keys=True),
                executor="client",
                status="error" if is_error else "complete",
                created_at=now,
            )
            delta.add_change(Change.create(tc))
            ids["tool_call_id"] = tc.id

            tr = ToolResult(
                id=get_new_id(),
                run_id=run_id,
                seq=seq * 10 + 3,
                call_id=call_id,
                is_error=is_error,
                text=result_text,
                attachments=list(output_attachments or []),
                created_at=now,
            )
            delta.add_change(Change.create(tr))
            ids["tool_result_id"] = tr.id

            if response_text:
                asst_msg = Message(
                    id=get_new_id(),
                    run_id=run_id,
                    seq=seq * 10 + 4,
                    role="assistant",
                    kind="text",
                    text=response_text,
                    attachments=[],
                    status="error" if is_error else "complete",
                    created_at=now,
                )
                delta.add_change(Change.create(asst_msg))
                ids["assistant_message_id"] = asst_msg.id

            commit = self._repo.commit(delta, message=f"step {seq}: {step_name}")
            ids["commit_id"] = commit.id
            return ids

    def finish_run(
        self,
        branch_name: str,
        *,
        request_id: str,
        run_id: str,
        status: str,
        metrics: dict[str, int | float | str | bool | None] | None = None,
        error: str | None = None,
    ) -> str:
        with self._lock:
            self._repo.checkout(branch_name)
            delta = Delta()
            req = self._repo.head_store.find_one(id=request_id)
            run = self._repo.head_store.find_one(id=run_id)
            if isinstance(req, Request):
                updated_req = req.copy()
                updated_req.status = status
                updated_req.error = error
                delta.add_change(Change.update(req, updated_req))
            if isinstance(run, Run):
                updated_run = run.copy()
                updated_run.status = status
                updated_run.metrics = dict(metrics) if metrics else None
                delta.add_change(Change.update(run, updated_run))
            if delta.is_empty():
                return ""
            commit = self._repo.commit(delta, message=f"finish ({status})")
            return commit.id

    def record_review(
        self,
        branch_name: str,
        *,
        target_id: str,
        verdict: str,
        correction: str | None = None,
        reward: float | None = None,
    ) -> dict[str, str]:
        """Attach a supervisor ``Review`` entity to any trajectory entity on ``branch_name``."""
        if verdict not in ("pending", "pass", "correct", "error"):
            raise ValueError(f"Invalid review verdict: {verdict!r}")
        with self._lock:
            self._repo.checkout(branch_name)
            rev = Review(
                id=get_new_id(),
                target_id=target_id,
                verdict=verdict,
                correction=correction,
                reward=reward,
                created_at=_utc_iso(),
            )
            delta = Delta()
            delta.add_change(Change.create(rev))
            commit = self._repo.commit(delta, message=f"review {target_id}: {verdict}")
            return {"review_id": rev.id, "commit_id": commit.id}

    def fork_privileged_branch(
        self,
        source_branch: str,
        *,
        from_commit_id: str | None = None,
        label: str = "privileged",
    ) -> str:
        """Fork a counterfactual/privileged trajectory branch from a commit."""
        with self._lock:
            self._repo.checkout(source_branch)
            graph = self._repo.get_commit_graph()
            if from_commit_id is None:
                head = graph.head_commit(source_branch)
                from_commit_id = head.id if head is not None else None
            short = get_new_id()[:6]
            new_branch = f"{label}/{source_branch}/{short}"
            self._repo.create_branch(new_branch, from_commit_id=from_commit_id)
            return new_branch

    def list_branches(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"name": b.name, "head_commit_id": b.head_commit_id}
                for b in self._repo.list_branches()
                if b.name != "main"
            ]

    def read_branch(self, branch_name: str) -> dict[str, Any]:
        with self._lock:
            self._repo.checkout(branch_name)
            entities = list(self._repo.head_store.find())
            commits = self._repo.get_commit_graph().branch_commits(branch_name)
            return {
                "branch": branch_name,
                "snapshot_hash": self._repo.hash_tree.root_hash(),
                "commit_count": len(commits),
                "commits": [
                    {"id": c.id, "parent_id": c.parent_id, "message": c.message}
                    for c in commits
                ],
                "entities": [
                    {"type_name": type(e).__name__, **e.asdict()} for e in entities
                ],
            }

    def export_distillation_samples(
        self,
        out_jsonl: str | Path,
        *,
        verdicts: tuple[str, ...] = ("error", "correct"),
    ) -> int:
        """Export reviewed trajectory steps into OPSD self-distillation JSONL records."""
        out_path = Path(out_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0

        with self._lock, out_path.open("w", encoding="utf-8") as fh:
            for b in self._repo.list_branches():
                if not b.name.startswith("run/"):
                    continue
                self._repo.checkout(b.name)
                entities = list(self._repo.head_store.find())
                reviews = [
                    e
                    for e in entities
                    if isinstance(e, Review) and e.verdict in verdicts
                ]
                if not reviews:
                    continue
                by_id = {e.id: e for e in entities}
                messages = sorted(
                    [e for e in entities if isinstance(e, Message)],
                    key=lambda m: m.seq,
                )
                for rev in reviews:
                    target = by_id.get(rev.target_id)
                    if not isinstance(target, Message):
                        continue
                    # Find preceding user prompt message in the same step
                    step_bucket = target.seq // 10
                    prompt_msg = next(
                        (
                            m
                            for m in messages
                            if m.run_id == target.run_id
                            and m.role == "user"
                            and m.seq // 10 == step_bucket
                        ),
                        None,
                    )
                    if prompt_msg is None or not prompt_msg.attachments:
                        continue
                    img_rel = prompt_msg.attachments[0]["path"]
                    img_abs = self.resolve_blob_path(img_rel)
                    if img_abs is None:
                        continue
                    sample = {
                        "branch": b.name,
                        "target_message_id": target.id,
                        "image_path": str(img_abs),
                        "prompt": prompt_msg.text,
                        "inference_output": target.text,
                        "verdict": rev.verdict,
                        "privileged_hint": rev.correction or "",
                        "reward": rev.reward,
                    }
                    fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    count += 1
        return count

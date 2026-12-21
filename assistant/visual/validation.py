"""Stratified validation store with per-example statistics and anti-regression gating.

Manages curated validation examples across four buckets:
- ``safety_invariant``: CAPTCHA, login wall, network error, blank/loading (always run, 0 regressions allowed)
- ``hard_regression``: real failures caught during supervision (always run until graduated)
- ``boundary_case``: tricky passing edge cases (always run)
- ``easy_anchor``: verified easy examples (stratified rotating sample per candidate, or full on request)

Examples automatically graduate from ``hard_regression`` -> ``easy_anchor`` after
passing ``GRADUATION_STREAK`` consecutive distinct evaluated versions, and any
``easy_anchor`` failure immediately demotes it back to ``hard_regression``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from assistant.training.privileged import (
    build_gaussian_soft_mask_image,
    build_privileged_question,
)
from assistant.visual.registry import DEFAULT_POLICY_DIR, PolicyRegistry, PolicyVersion
from assistant.visual.subtasks import (
    SUBTASK_SPECS,
    get_subtask_spec,
)
from assistant.visual.vlm_client import VlmClient, resize_for_vlm

log = logging.getLogger(__name__)

VALID_BUCKETS = (
    "safety_invariant",
    "hard_regression",
    "boundary_case",
    "easy_anchor",
)
VALID_SPLITS = ("eval", "adaptation")
GRADUATION_STREAK = 3


def format_trajectory_uri(source_branch: str, source_seq: int, subtask: str) -> str:
    """Format canonical trajectory sample provenance URI ``vii-traj://<branch>#seq=<N>&subtask=<name>``."""
    b = (source_branch or "").strip()
    if not b:
        return ""
    return f"vii-traj://{b}#seq={int(source_seq)}&subtask={subtask}"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ValidationExample:
    example_id: str
    subtask: str
    image_path: str
    bucket: str = "hard_regression"
    split: str = "eval"  # eval (held-out) | adaptation (used for hint/LoRA derivation)
    rule_id: str = ""
    trajectory_uri: str = ""
    crop_bbox_0_1000: tuple[int, int, int, int] | None = None
    failure_tags: list[str] = field(default_factory=list)
    reference: dict[str, Any] = field(default_factory=dict)
    source_branch: str = ""
    source_seq: int = 0
    screen_group: str = ""
    prompt_override: str = ""  # e.g. locate_element target description
    verified_privileged_hint: str = ""
    privileged_bbox_0_1000: tuple[int, int, int, int] | None = None
    privileged_verified: bool = False
    times_evaluated: int = 0
    times_passed: int = 0
    consecutive_passes: int = 0
    last_status: str = "never"
    last_version_id: str = ""
    created_at: str = field(default_factory=_utc_iso)

    @property
    def pass_rate(self) -> float:
        return (
            self.times_passed / float(self.times_evaluated)
            if self.times_evaluated > 0
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pass_rate"] = round(self.pass_rate, 4)
        return d


class ValidationStore:
    """SQLite-backed validation suite & per-example historical stats tracker."""

    def __init__(self, root_dir: str | Path = DEFAULT_POLICY_DIR) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir = self.root_dir / "blobs"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "validation.db"
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS validation_examples (
                example_id TEXT PRIMARY KEY,
                subtask TEXT NOT NULL,
                image_path TEXT NOT NULL,
                bucket TEXT NOT NULL,
                crop_bbox_json TEXT,
                failure_tags_json TEXT NOT NULL,
                reference_json TEXT NOT NULL,
                source_branch TEXT NOT NULL DEFAULT '',
                source_seq INTEGER NOT NULL DEFAULT 0,
                screen_group TEXT NOT NULL DEFAULT '',
                prompt_override TEXT NOT NULL DEFAULT '',
                verified_privileged_hint TEXT NOT NULL DEFAULT '',
                privileged_bbox_json TEXT,
                privileged_verified INTEGER NOT NULL DEFAULT 0,
                times_evaluated INTEGER NOT NULL DEFAULT 0,
                times_passed INTEGER NOT NULL DEFAULT 0,
                consecutive_passes INTEGER NOT NULL DEFAULT 0,
                last_status TEXT NOT NULL DEFAULT 'never',
                last_version_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS validation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                eval_run_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                example_id TEXT NOT NULL,
                passed INTEGER NOT NULL,
                score REAL NOT NULL,
                reason TEXT NOT NULL,
                raw_output TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                evaluated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_val_results_ver
                ON validation_results(version_id, example_id);
            """)
        # Idempotent schema migration for existing validation.db files
        existing_cols = {
            r[1]
            for r in self._conn.execute(
                "PRAGMA table_info(validation_examples)"
            ).fetchall()
        }
        if "split" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE validation_examples ADD COLUMN split TEXT NOT NULL DEFAULT 'eval'"
            )
        if "rule_id" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE validation_examples ADD COLUMN rule_id TEXT NOT NULL DEFAULT ''"
            )
        if "trajectory_uri" not in existing_cols:
            self._conn.execute(
                "ALTER TABLE validation_examples ADD COLUMN trajectory_uri TEXT NOT NULL DEFAULT ''"
            )
        self._conn.commit()
        self._migrate_blob_paths()

    def _migrate_blob_paths(self) -> None:
        """Normalize absolute or stale moved blob paths to portable ``blobs/<name>`` paths."""
        rows = self._conn.execute(
            "SELECT example_id, image_path FROM validation_examples"
        ).fetchall()
        updates: list[tuple[str, str]] = []
        for row in rows:
            raw = str(row["image_path"] or "")
            if not raw or raw.startswith("blobs/"):
                continue
            p = Path(raw)
            if p.is_absolute():
                candidate = self.blobs_dir / p.name
                if candidate.is_file():
                    updates.append((f"blobs/{p.name}", row["example_id"]))
        if updates:
            self._conn.executemany(
                "UPDATE validation_examples SET image_path = ? WHERE example_id = ?",
                updates,
            )
            self._conn.commit()
            log.info(
                "Normalized %d ValidationStore blob paths to portable blobs/<name> entries.",
                len(updates),
            )

    def _resolve_image_path(self, stored_path: str) -> str:
        """Resolve portable ``blobs/<name>`` or stale moved absolute paths against ``self.root_dir``."""
        raw = str(stored_path or "").strip()
        if not raw:
            return ""
        p = Path(raw)
        if not p.is_absolute():
            rel = self.root_dir / p
            if rel.is_file():
                return str(rel)
            fallback = self.blobs_dir / p.name
            if fallback.is_file():
                return str(fallback)
            return str(rel)
        if p.is_file():
            return str(p)
        fallback = self.blobs_dir / p.name
        if fallback.is_file():
            return str(fallback)
        return str(p)

    def _snapshot_image(self, src_path: str | Path) -> str:
        """Copy image into immutable validation blobs dir and return portable ``blobs/<name>``."""
        src = Path(src_path)
        if not src.is_file():
            raise FileNotFoundError(f"Validation image not found: {src}")
        data = src.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        ext = src.suffix.lower() or ".png"
        dst = self.blobs_dir / f"{digest[:24]}{ext}"
        if not dst.is_file():
            shutil.copy2(src, dst)
        return f"blobs/{dst.name}"

    def _row_to_example(self, row: sqlite3.Row) -> ValidationExample:
        crop = json.loads(row["crop_bbox_json"]) if row["crop_bbox_json"] else None
        pb = (
            json.loads(row["privileged_bbox_json"])
            if row["privileged_bbox_json"]
            else None
        )
        row_keys = set(row.keys())
        src_b = row["source_branch"]
        src_s = int(row["source_seq"])
        traj_uri = (
            row["trajectory_uri"]
            if "trajectory_uri" in row_keys and row["trajectory_uri"]
            else format_trajectory_uri(src_b, src_s, row["subtask"])
        )
        return ValidationExample(
            example_id=row["example_id"],
            subtask=row["subtask"],
            image_path=self._resolve_image_path(row["image_path"]),
            bucket=row["bucket"],
            split=row["split"] if "split" in row_keys and row["split"] else "eval",
            rule_id=row["rule_id"] if "rule_id" in row_keys else "",
            trajectory_uri=traj_uri,
            crop_bbox_0_1000=tuple(crop) if crop else None,
            failure_tags=json.loads(row["failure_tags_json"]),
            reference=json.loads(row["reference_json"]),
            source_branch=row["source_branch"],
            source_seq=int(row["source_seq"]),
            screen_group=row["screen_group"],
            prompt_override=row["prompt_override"],
            verified_privileged_hint=row["verified_privileged_hint"],
            privileged_bbox_0_1000=tuple(pb) if pb else None,
            privileged_verified=bool(row["privileged_verified"]),
            times_evaluated=int(row["times_evaluated"]),
            times_passed=int(row["times_passed"]),
            consecutive_passes=int(row["consecutive_passes"]),
            last_status=row["last_status"],
            last_version_id=row["last_version_id"],
            created_at=row["created_at"],
        )

    def upsert_example(
        self,
        *,
        subtask: str,
        image_path: str | Path,
        reference: dict[str, Any],
        bucket: str = "hard_regression",
        split: str = "eval",
        rule_id: str = "",
        trajectory_uri: str = "",
        crop_bbox_0_1000: tuple[int, int, int, int] | None = None,
        failure_tags: list[str] | None = None,
        source_branch: str = "",
        source_seq: int = 0,
        screen_group: str = "",
        prompt_override: str = "",
        verified_privileged_hint: str = "",
        privileged_bbox_0_1000: tuple[int, int, int, int] | None = None,
        privileged_verified: bool = False,
        example_id: str | None = None,
    ) -> ValidationExample:
        if subtask not in SUBTASK_SPECS:
            raise KeyError(f"Unknown subtask: {subtask!r}")
        if bucket not in VALID_BUCKETS:
            raise ValueError(f"Invalid bucket: {bucket!r}")
        if split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split: {split!r} (must be one of {VALID_SPLITS})"
            )

        snap_path = self._snapshot_image(image_path)
        if not example_id:
            key = (
                f"{subtask}|{Path(snap_path).name}|{crop_bbox_0_1000}|{prompt_override}"
            )
            example_id = f"ex_{hashlib.sha256(key.encode()).hexdigest()[:12]}"

        eff_traj_uri = trajectory_uri or format_trajectory_uri(
            source_branch, source_seq, subtask
        )
        existing = self.get_example(example_id)
        tags = sorted(set(failure_tags or []))
        if existing is not None:
            tags = sorted(set(existing.failure_tags) | set(tags))
            hint = verified_privileged_hint or existing.verified_privileged_hint
            p_ver = privileged_verified or existing.privileged_verified
            p_box = privileged_bbox_0_1000 or existing.privileged_bbox_0_1000
            eff_rule = rule_id or existing.rule_id
            eff_uri = eff_traj_uri or existing.trajectory_uri
            self._conn.execute(
                """
                UPDATE validation_examples
                SET bucket = ?, split = ?, rule_id = ?, trajectory_uri = ?,
                    failure_tags_json = ?, reference_json = ?,
                    verified_privileged_hint = ?, privileged_bbox_json = ?,
                    privileged_verified = ?
                WHERE example_id = ?
                """,
                (
                    bucket,
                    split,
                    eff_rule,
                    eff_uri,
                    json.dumps(tags),
                    json.dumps(reference, ensure_ascii=False),
                    hint,
                    json.dumps(list(p_box)) if p_box else None,
                    int(p_ver),
                    example_id,
                ),
            )
            self._conn.commit()
            return self.get_example(example_id)  # type: ignore[return-value]

        now = _utc_iso()
        self._conn.execute(
            """
            INSERT INTO validation_examples (
                example_id, subtask, image_path, bucket, split, rule_id, trajectory_uri,
                crop_bbox_json, failure_tags_json, reference_json, source_branch, source_seq,
                screen_group, prompt_override, verified_privileged_hint,
                privileged_bbox_json, privileged_verified, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                example_id,
                subtask,
                snap_path,
                bucket,
                split,
                rule_id,
                eff_traj_uri,
                json.dumps(list(crop_bbox_0_1000)) if crop_bbox_0_1000 else None,
                json.dumps(tags),
                json.dumps(reference, ensure_ascii=False),
                source_branch,
                int(source_seq),
                screen_group or Path(snap_path).stem,
                prompt_override,
                verified_privileged_hint,
                (
                    json.dumps(list(privileged_bbox_0_1000))
                    if privileged_bbox_0_1000
                    else None
                ),
                int(privileged_verified),
                now,
            ),
        )
        self._conn.commit()
        return self.get_example(example_id)  # type: ignore[return-value]

    def get_example(self, example_id: str) -> ValidationExample | None:
        row = self._conn.execute(
            "SELECT * FROM validation_examples WHERE example_id = ?", (example_id,)
        ).fetchone()
        return self._row_to_example(row) if row is not None else None

    def list_examples(
        self,
        *,
        subtask: str | None = None,
        bucket: str | None = None,
        split: str | None = None,
        rule_id: str | None = None,
        privileged_verified_only: bool = False,
    ) -> list[ValidationExample]:
        clauses: list[str] = []
        params: list[Any] = []
        if subtask:
            clauses.append("subtask = ?")
            params.append(subtask)
        if bucket:
            clauses.append("bucket = ?")
            params.append(bucket)
        if split:
            clauses.append("split = ?")
            params.append(split)
        if rule_id:
            clauses.append("rule_id = ?")
            params.append(rule_id)
        if privileged_verified_only:
            clauses.append("privileged_verified = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM validation_examples {where} ORDER BY created_at ASC",
            params,
        ).fetchall()
        return [self._row_to_example(r) for r in rows]

    def select_evaluation_slice(
        self,
        *,
        seed_key: str,
        easy_anchors_per_subtask: int = 3,
        full: bool = False,
        subtasks: list[str] | None = None,
        exclude_policy_adaptation: PolicyVersion | None = None,
        include_adaptation: bool = False,
    ) -> list[ValidationExample]:
        """Select the stratified held-out validation slice for a candidate evaluation.

        Excludes ``split == "adaptation"`` samples (and any sample/screen_group
        explicitly bound as an adaptation source in ``exclude_policy_adaptation``)
        so rules are never scored on the exact frames used to derive them.
        """
        all_ex = self.list_examples()
        if subtasks:
            allowed = set(subtasks)
            all_ex = [e for e in all_ex if e.subtask in allowed]

        if not include_adaptation:
            bound_uris = (
                exclude_policy_adaptation.adaptation_sample_uris()
                if exclude_policy_adaptation is not None
                else set()
            )
            # Collect screen_groups of any adaptation samples so near-duplicate
            # scroll frames cannot leak across adaptation -> eval for the same subtask.
            adapt_groups: set[tuple[str, str]] = set()
            for ex in all_ex:
                is_adapt = ex.split == "adaptation" or (
                    bool(ex.trajectory_uri) and ex.trajectory_uri in bound_uris
                )
                if is_adapt and ex.screen_group:
                    adapt_groups.add((ex.subtask, ex.screen_group))

            filtered: list[ValidationExample] = []
            for ex in all_ex:
                if ex.split == "adaptation":
                    continue
                if ex.trajectory_uri and ex.trajectory_uri in bound_uris:
                    continue
                if (
                    ex.bucket != "safety_invariant"
                    and ex.screen_group
                    and (ex.subtask, ex.screen_group) in adapt_groups
                ):
                    continue
                filtered.append(ex)
            all_ex = filtered

        selected: list[ValidationExample] = []
        anchors_by_subtask: dict[str, list[ValidationExample]] = {}
        for ex in all_ex:
            if ex.bucket == "easy_anchor" and not full:
                anchors_by_subtask.setdefault(ex.subtask, []).append(ex)
            else:
                selected.append(ex)

        rng = random.Random(hashlib.sha256(seed_key.encode()).hexdigest())
        for st in sorted(anchors_by_subtask):
            pool = list(anchors_by_subtask[st])
            if len(pool) <= easy_anchors_per_subtask:
                selected.extend(pool)
            else:
                # Prioritize least-recently-evaluated anchors with seeded tiebreak
                rng.shuffle(pool)
                pool.sort(key=lambda e: e.times_evaluated)
                selected.extend(pool[:easy_anchors_per_subtask])

        return selected

    def record_eval_outcome(
        self,
        *,
        eval_run_id: str,
        version_id: str,
        example_id: str,
        passed: bool,
        score: float,
        reason: str,
        raw_output: str,
        latency_ms: float,
        update_lifecycle: bool = True,
    ) -> ValidationExample | None:
        now = _utc_iso()
        self._conn.execute(
            """
            INSERT INTO validation_results (
                eval_run_id, version_id, example_id, passed, score, reason,
                raw_output, latency_ms, evaluated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_run_id,
                version_id,
                example_id,
                int(passed),
                float(score),
                reason,
                raw_output,
                float(latency_ms),
                now,
            ),
        )
        ex = self.get_example(example_id)
        if ex is not None and update_lifecycle:
            new_eval = ex.times_evaluated + 1
            new_pass = ex.times_passed + (1 if passed else 0)
            distinct_ver = version_id != ex.last_version_id
            if passed:
                new_streak = ex.consecutive_passes + (1 if distinct_ver else 0)
            else:
                new_streak = 0

            new_bucket = ex.bucket
            if (
                ex.bucket == "hard_regression"
                and passed
                and new_streak >= GRADUATION_STREAK
            ):
                new_bucket = "easy_anchor"
            elif ex.bucket == "easy_anchor" and not passed:
                new_bucket = "hard_regression"

            self._conn.execute(
                """
                UPDATE validation_examples
                SET bucket = ?, times_evaluated = ?, times_passed = ?,
                    consecutive_passes = ?, last_status = ?, last_version_id = ?
                WHERE example_id = ?
                """,
                (
                    new_bucket,
                    new_eval,
                    new_pass,
                    new_streak,
                    "pass" if passed else "fail",
                    version_id,
                    example_id,
                ),
            )
        self._conn.commit()
        return self.get_example(example_id)

    def stats_summary(self) -> dict[str, Any]:
        examples = self.list_examples()
        by_bucket: dict[str, int] = {b: 0 for b in VALID_BUCKETS}
        by_subtask: dict[str, int] = {}
        by_split: dict[str, int] = {s: 0 for s in VALID_SPLITS}
        by_rule_id: dict[str, int] = {}
        verified_distill = 0
        for ex in examples:
            by_bucket[ex.bucket] = by_bucket.get(ex.bucket, 0) + 1
            by_subtask[ex.subtask] = by_subtask.get(ex.subtask, 0) + 1
            by_split[ex.split] = by_split.get(ex.split, 0) + 1
            if ex.rule_id:
                by_rule_id[ex.rule_id] = by_rule_id.get(ex.rule_id, 0) + 1
            if ex.privileged_verified:
                verified_distill += 1
        return {
            "total_examples": len(examples),
            "by_bucket": by_bucket,
            "by_split": by_split,
            "by_subtask": by_subtask,
            "by_rule_id": by_rule_id,
            "verified_distillation_ready": verified_distill,
        }

    def export_verified_distillation_jsonl(
        self,
        out_jsonl: str | Path,
        *,
        policy: PolicyVersion | None = None,
    ) -> int:
        """Export all privileged-verified examples into OPSD ``SelfDistillSample`` JSONL."""
        out_path = Path(out_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        examples = self.list_examples(privileged_verified_only=True)
        count = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for ex in examples:
                base_p = (
                    policy.prompt_for(ex.subtask)
                    if policy is not None
                    else SUBTASK_SPECS[ex.subtask].default_prompt
                )
                prompt = compose_example_prompt(ex.subtask, base_p, ex.prompt_override)
                row = {
                    "sample_id": ex.example_id,
                    "subtask": ex.subtask,
                    "image_path": ex.image_path,
                    "crop_bbox_0_1000": (
                        list(ex.crop_bbox_0_1000) if ex.crop_bbox_0_1000 else None
                    ),
                    "prompt": prompt,
                    "gt_bbox_0_1000": (
                        list(ex.privileged_bbox_0_1000)
                        if ex.privileged_bbox_0_1000
                        else None
                    ),
                    "privileged_hint": ex.verified_privileged_hint,
                    "screen_group": ex.screen_group,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        return count


def compose_example_prompt(
    subtask: str,
    policy_prompt: str,
    prompt_override: str,
) -> str:
    """Combine a policy's subtask prompt with an example's dynamic prompt/memory suffix.

    - For ``plan_frame_action``, ``prompt_override`` stores the archived
      ``COMPACT MEMORY STATE ...`` block so candidate policy edits are evaluated
      against the same per-step memory context.
    - For ``locate_element`` (or any full override), ``prompt_override`` replaces the prompt.
    """
    override = (prompt_override or "").strip()
    if not override:
        return policy_prompt
    if subtask == "plan_frame_action" and override.startswith("COMPACT MEMORY STATE"):
        return f"{policy_prompt}\n\n{override}"
    return override


def load_example_image(
    image_path: str | Path,
    crop_bbox_0_1000: tuple[int, int, int, int] | None = None,
    *,
    max_width: int = 1280,
) -> Image.Image:
    """Load an example screenshot and apply its recorded post crop if present."""
    img = Image.open(image_path).convert("RGB")
    if crop_bbox_0_1000 is not None:
        w, h = img.size
        x1 = max(0, min(w - 1, round(crop_bbox_0_1000[0] / 1000.0 * w)))
        y1 = max(0, min(h - 1, round(crop_bbox_0_1000[1] / 1000.0 * h)))
        x2 = max(x1 + 1, min(w, round(crop_bbox_0_1000[2] / 1000.0 * w)))
        y2 = max(y1 + 1, min(h, round(crop_bbox_0_1000[3] / 1000.0 * h)))
        img = img.crop((x1, y1, x2, y2))
        return resize_for_vlm(img, max_width=min(max_width, 1024))
    return resize_for_vlm(img, max_width=max_width)


async def evaluate_policy_on_examples(
    vlm: VlmClient,
    policy: PolicyVersion,
    examples: list[ValidationExample],
    *,
    store: ValidationStore | None = None,
    eval_run_id: str | None = None,
    update_lifecycle: bool = True,
    use_privileged: bool = False,
) -> dict[str, Any]:
    """Run ``policy`` against ``examples`` and return detailed per-example & bucket metrics."""
    run_id = eval_run_id or f"eval_{policy.version_id}_{int(time.time())}"

    # Ensure model state matches the policy under test; per-subtask LoRAs load lazily below
    st = (await vlm.status()).get("model", {})
    if st.get("state") != "loaded" or st.get("model_key") != policy.model_key:
        await vlm.load_model(policy.model_key, wait=True)
    loaded_adapter: str | None = st.get("adapter")
    if policy.adapter_name and loaded_adapter != policy.adapter_name:
        await vlm.load_adapter(policy.adapter_name)
        loaded_adapter = policy.adapter_name

    results: list[dict[str, Any]] = []
    bucket_counts: dict[str, list[int]] = {}
    subtask_counts: dict[str, list[int]] = {}

    for ex in examples:
        spec = get_subtask_spec(ex.subtask)
        target_adapter = policy.adapter_for(ex.subtask)
        if target_adapter and target_adapter != loaded_adapter:
            await vlm.load_adapter(target_adapter)
            loaded_adapter = target_adapter
        img = load_example_image(ex.image_path, ex.crop_bbox_0_1000)
        prompt = compose_example_prompt(
            ex.subtask, policy.prompt_for(ex.subtask), ex.prompt_override
        )

        if use_privileged:
            has_mask = ex.privileged_bbox_0_1000 is not None
            if has_mask and ex.privileged_bbox_0_1000 is not None:
                img = build_gaussian_soft_mask_image(img, ex.privileged_bbox_0_1000)
            prompt = build_privileged_question(
                prompt,
                privileged_hint=ex.verified_privileged_hint,
                has_visual_mask=has_mask,
            )

        msgs = [
            {
                "role": "system",
                "content": [{"type": "text", "text": policy.system_prompt}],
            },
            {"role": "user", "content": [{"type": "image"}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        t0 = time.monotonic()
        res = await vlm.generate(
            msgs,
            [img],
            generation_params={
                "max_new_tokens": spec.max_new_tokens,
                "temperature": 0.0,
            },
            use_adapter=bool(target_adapter),
        )
        latency_ms = (time.monotonic() - t0) * 1000.0
        raw_text = str(res.get("text", "")) if res.get("status") == "success" else ""
        parsed, _ = spec.parser(raw_text) if raw_text else (None, False)
        passed, score, reason = spec.scorer(parsed, ex.reference)

        if store is not None:
            store.record_eval_outcome(
                eval_run_id=run_id,
                version_id=policy.version_id,
                example_id=ex.example_id,
                passed=passed,
                score=score,
                reason=reason,
                raw_output=raw_text,
                latency_ms=latency_ms,
                update_lifecycle=update_lifecycle,
            )

        b_stat = bucket_counts.setdefault(ex.bucket, [0, 0])
        b_stat[1] += 1
        if passed:
            b_stat[0] += 1

        s_stat = subtask_counts.setdefault(ex.subtask, [0, 0])
        s_stat[1] += 1
        if passed:
            s_stat[0] += 1

        results.append(
            {
                "example_id": ex.example_id,
                "subtask": ex.subtask,
                "bucket": ex.bucket,
                "split": ex.split,
                "rule_id": ex.rule_id,
                "trajectory_uri": ex.trajectory_uri,
                "passed": passed,
                "score": round(score, 4),
                "reason": reason,
                "latency_ms": round(latency_ms, 1),
            }
        )

    total = len(results)
    passed_n = sum(1 for r in results if r["passed"])
    safety_p, safety_t = bucket_counts.get("safety_invariant", [0, 0])
    return {
        "eval_run_id": run_id,
        "version_id": policy.version_id,
        "model_key": policy.model_key,
        "adapter_name": policy.adapter_name,
        "total": total,
        "passed": passed_n,
        "pass_rate": round(passed_n / total, 4) if total else 1.0,
        "safety_pass_rate": round(safety_p / safety_t, 4) if safety_t else 1.0,
        "by_bucket": {
            b: {
                "passed": c[0],
                "total": c[1],
                "rate": round(c[0] / c[1], 4) if c[1] else 1.0,
            }
            for b, c in bucket_counts.items()
        },
        "by_subtask": {
            s: {
                "passed": c[0],
                "total": c[1],
                "rate": round(c[0] / c[1], 4) if c[1] else 1.0,
            }
            for s, c in subtask_counts.items()
        },
        "results": results,
    }


def compare_paired_evaluations(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    baseline_policy: PolicyVersion,
    candidate_policy: PolicyVersion,
) -> dict[str, Any]:
    """Compute paired fix/regression comparison and promotion gate decision."""
    base_by_id = {r["example_id"]: r for r in baseline_report.get("results", [])}
    cand_by_id = {r["example_id"]: r for r in candidate_report.get("results", [])}

    fixed: list[str] = []
    regressed: list[str] = []
    safety_regressed: list[str] = []
    unchanged_pass: list[str] = []
    unchanged_fail: list[str] = []
    regressed_by_rule: dict[str, list[str]] = {}

    for ex_id, cr in cand_by_id.items():
        br = base_by_id.get(ex_id)
        if br is None:
            continue
        bp, cp = bool(br["passed"]), bool(cr["passed"])
        if not bp and cp:
            fixed.append(ex_id)
        elif bp and not cp:
            regressed.append(ex_id)
            if cr.get("bucket") == "safety_invariant":
                safety_regressed.append(ex_id)
            rid = str(cr.get("rule_id") or br.get("rule_id") or "").strip()
            if rid:
                regressed_by_rule.setdefault(rid, []).append(ex_id)
        elif bp and cp:
            unchanged_pass.append(ex_id)
        else:
            unchanged_fail.append(ex_id)

    superseded_rules = candidate_policy.superseded_rule_ids()
    rule_conflicts = [
        {
            "rule_id": rid,
            "regressed_count": len(eids),
            "regressed_example_ids": eids,
            "superseded_by_candidate": rid in superseded_rules,
        }
        for rid, eids in sorted(regressed_by_rule.items())
    ]

    budget_violations = candidate_policy.check_budgets()
    net_gain = len(fixed) - len(regressed)
    cand_has_adapter = bool(candidate_policy.adapter_name) or any(
        candidate_policy.subtask_adapters.values()
    )
    base_has_adapter = bool(baseline_policy.adapter_name) or any(
        baseline_policy.subtask_adapters.values()
    )
    prompt_shorter_or_lora = (
        candidate_policy.total_prompt_chars() < baseline_policy.total_prompt_chars()
        or (cand_has_adapter and not base_has_adapter)
    )
    can_promote = (
        not budget_violations
        and len(safety_regressed) == 0
        and (net_gain > 0 or (net_gain == 0 and bool(prompt_shorter_or_lora)))
    )

    reasons: list[str] = []
    if budget_violations:
        reasons.append("budget_exceeded: " + "; ".join(budget_violations))
    if safety_regressed:
        reasons.append(f"safety_regressions={len(safety_regressed)}")
    if rule_conflicts:
        conflict_desc = ", ".join(
            f"{rc['rule_id']}({rc['regressed_count']}{'*superseded' if rc['superseded_by_candidate'] else ''})"
            for rc in rule_conflicts
        )
        reasons.append(f"rule_conflicts=[{conflict_desc}]")
    if net_gain < 0:
        reasons.append(f"net_regression={net_gain}")
    elif net_gain == 0 and not prompt_shorter_or_lora:
        reasons.append("no_improvement_over_baseline")
    if can_promote:
        reasons.append(
            f"approved (fixed={len(fixed)}, regressed={len(regressed)}, safety_regressed=0)"
        )

    return {
        "baseline_version": baseline_policy.version_id,
        "candidate_version": candidate_policy.version_id,
        "baseline_pass_rate": baseline_report.get("pass_rate", 0.0),
        "candidate_pass_rate": candidate_report.get("pass_rate", 0.0),
        "fixed": fixed,
        "regressed": regressed,
        "safety_regressed": safety_regressed,
        "rule_conflicts": rule_conflicts,
        "unchanged_pass": len(unchanged_pass),
        "unchanged_fail": len(unchanged_fail),
        "net_gain": net_gain,
        "budget_violations": budget_violations,
        "can_promote": can_promote,
        "decision_reason": "; ".join(reasons),
    }


async def validate_and_maybe_promote(
    vlm: VlmClient,
    registry: PolicyRegistry,
    store: ValidationStore,
    candidate_version_id: str,
    *,
    auto_promote: bool = False,
    full: bool = False,
    easy_anchors_per_subtask: int = 3,
    subtasks: list[str] | None = None,
) -> dict[str, Any]:
    """Run paired baseline-vs-candidate validation and optionally promote candidate."""
    baseline = registry.get_active()
    candidate = registry.get(candidate_version_id)
    examples = store.select_evaluation_slice(
        seed_key=f"{baseline.version_id}->{candidate.version_id}",
        easy_anchors_per_subtask=easy_anchors_per_subtask,
        full=full,
        subtasks=subtasks,
        exclude_policy_adaptation=candidate,
    )
    if not examples:
        return {
            "error": "No held-out eval examples in store. Seed or audit trajectories first.",
            "can_promote": False,
            "promoted": False,
        }

    base_rep = await evaluate_policy_on_examples(
        vlm, baseline, examples, store=store, update_lifecycle=False
    )
    cand_rep = await evaluate_policy_on_examples(
        vlm, candidate, examples, store=store, update_lifecycle=True
    )
    cmp = compare_paired_evaluations(
        base_rep, cand_rep, baseline_policy=baseline, candidate_policy=candidate
    )
    summary = {
        "evaluated_at": _utc_iso(),
        "slice_size": len(examples),
        "baseline_pass_rate": base_rep["pass_rate"],
        "candidate_pass_rate": cand_rep["pass_rate"],
        "safety_pass_rate": cand_rep["safety_pass_rate"],
        "fixed": cmp["fixed"],
        "regressed": cmp["regressed"],
        "safety_regressed": cmp["safety_regressed"],
        "rule_conflicts": cmp["rule_conflicts"],
        "can_promote": cmp["can_promote"],
        "decision_reason": cmp["decision_reason"],
    }
    registry.record_validation(candidate.version_id, summary)

    promoted = False
    if auto_promote and cmp["can_promote"]:
        registry.promote(candidate.version_id)
        promoted = True
    elif auto_promote and not cmp["can_promote"]:
        registry.set_status(candidate.version_id, "rejected")

    return {
        "baseline": base_rep,
        "candidate": cand_rep,
        "comparison": cmp,
        "promoted": promoted,
    }

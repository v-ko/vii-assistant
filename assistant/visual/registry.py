"""Versioned Policy Registry for visual context prompts and LoRA adapters.

Tracks immutable ``PolicyVersion`` snapshots (baseline, context edits, LoRA
adapters, or hybrids), enforces per-subtask prompt character budgets to prevent
context bloat, and gates promotion to ``active`` on regression validation.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from assistant.visual.subtasks import (
    SHARED_VISUAL_SYSTEM_PROMPT,
    SUBTASK_SPECS,
    default_subtask_prompts,
)

DEFAULT_POLICY_DIR = (
    Path.home() / ".local" / "share" / "vii-assistant" / "visual_policy"
)
MAX_SYSTEM_PROMPT_CHARS = 700
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class PolicyVersion:
    """One immutable, versioned visual policy (context prompts + per-subtask LoRA adapters + rule provenance)."""

    version_id: str
    parent_version_id: str | None
    kind: str  # baseline | context | adapter | hybrid
    model_key: str = "gui_owl_1_5_4b"
    adapter_name: str | None = None
    subtask_adapters: dict[str, str | None] = field(default_factory=dict)
    rule_bindings: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT
    subtask_prompts: dict[str, str] = field(default_factory=default_subtask_prompts)
    status: str = "candidate"  # candidate | active | rejected | retired
    notes: str = ""
    created_at: str = field(default_factory=_utc_iso)
    validation_summary: dict[str, Any] | None = None

    def prompt_for(self, subtask: str) -> str:
        if subtask in self.subtask_prompts:
            return self.subtask_prompts[subtask]
        return SUBTASK_SPECS[subtask].default_prompt

    def adapter_for(self, subtask: str) -> str | None:
        """Return per-subtask LoRA adapter name, falling back to policy-wide ``adapter_name``."""
        if subtask in self.subtask_adapters:
            return self.subtask_adapters[subtask]
        return self.adapter_name

    def adaptation_sample_uris(self) -> set[str]:
        """Collect all ``vii-traj://...`` sample URIs explicitly marked as adaptation sources."""
        out: set[str] = set()
        for rb in self.rule_bindings:
            for uri in rb.get("adaptation_samples") or []:
                s = str(uri).strip()
                if s:
                    out.add(s)
        return out

    def superseded_rule_ids(self) -> set[str]:
        """Return rule IDs explicitly superseded by this PolicyVersion."""
        out: set[str] = set()
        for rb in self.rule_bindings:
            sup = str(rb.get("supersedes_rule_id") or "").strip()
            if sup:
                out.add(sup)
        return out

    def check_budgets(self) -> list[str]:
        """Return budget violation strings (empty means within anti-bloat limits)."""
        violations: list[str] = []
        if len(self.system_prompt) > MAX_SYSTEM_PROMPT_CHARS:
            violations.append(
                f"system_prompt ({len(self.system_prompt)} chars > {MAX_SYSTEM_PROMPT_CHARS})"
            )
        for name, spec in SUBTASK_SPECS.items():
            p = self.prompt_for(name)
            if len(p) > spec.max_prompt_chars:
                violations.append(f"{name} ({len(p)} chars > {spec.max_prompt_chars})")
        return violations

    def total_prompt_chars(self) -> int:
        return len(self.system_prompt) + sum(
            len(self.prompt_for(k)) for k in SUBTASK_SPECS
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyVersion:
        prompts = default_subtask_prompts()
        prompts.update(data.get("subtask_prompts") or {})
        return cls(
            version_id=str(data["version_id"]),
            parent_version_id=data.get("parent_version_id"),
            kind=str(data.get("kind", "context")),
            model_key=str(data.get("model_key", "gui_owl_1_5_4b")),
            adapter_name=data.get("adapter_name"),
            subtask_adapters=dict(data.get("subtask_adapters") or {}),
            rule_bindings=list(data.get("rule_bindings") or []),
            system_prompt=str(data.get("system_prompt") or SHARED_VISUAL_SYSTEM_PROMPT),
            subtask_prompts=prompts,
            status=str(data.get("status", "candidate")),
            notes=str(data.get("notes", "")),
            created_at=str(data.get("created_at") or _utc_iso()),
            validation_summary=data.get("validation_summary"),
        )


class PolicyRegistry:
    """File-backed versioned registry for visual context and LoRA policies."""

    def __init__(self, root_dir: str | Path = DEFAULT_POLICY_DIR) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir = self.root_dir / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "registry.json"
        self._ensure_initialized()

    def _read_index(self) -> dict[str, Any]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _write_index(self, data: dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def _save_version(self, pv: PolicyVersion) -> None:
        p = self.versions_dir / f"{pv.version_id}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(pv.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp.replace(p)

    def _ensure_initialized(self) -> None:
        if self.index_path.is_file():
            return
        base = PolicyVersion(
            version_id="v0001_baseline",
            parent_version_id=None,
            kind="baseline",
            model_key="gui_owl_1_5_4b",
            adapter_name=None,
            system_prompt=SHARED_VISUAL_SYSTEM_PROMPT,
            subtask_prompts=default_subtask_prompts(),
            status="active",
            notes="Initial visual assistant baseline prompts.",
        )
        self._save_version(base)
        self._write_index(
            {
                "active_version_id": base.version_id,
                "next_seq": 2,
                "versions": [base.version_id],
            }
        )

    def get(self, version_id: str) -> PolicyVersion:
        p = self.versions_dir / f"{version_id}.json"
        if not p.is_file():
            raise KeyError(f"PolicyVersion not found: {version_id!r}")
        return PolicyVersion.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def get_active(self) -> PolicyVersion:
        idx = self._read_index()
        return self.get(idx["active_version_id"])

    def list_versions(self) -> list[PolicyVersion]:
        idx = self._read_index()
        out: list[PolicyVersion] = []
        for vid in idx.get("versions", []):
            try:
                out.append(self.get(vid))
            except KeyError:
                continue
        return out

    def create_candidate(
        self,
        *,
        label: str,
        kind: str = "context",
        parent_version_id: str | None = None,
        model_key: str | None = None,
        adapter_name: str | None = None,
        subtask_adapter_overrides: dict[str, str | None] | None = None,
        rule_bindings_append: list[dict[str, Any]] | None = None,
        clear_adapter: bool = False,
        system_prompt: str | None = None,
        subtask_prompt_overrides: dict[str, str] | None = None,
        notes: str = "",
        enforce_budget: bool = True,
    ) -> PolicyVersion:
        """Create a new candidate PolicyVersion inheriting from ``parent_version_id``."""
        idx = self._read_index()
        parent = self.get(parent_version_id or idx["active_version_id"])
        seq = int(idx.get("next_seq", len(idx.get("versions", [])) + 1))
        slug = _SAFE_SLUG_RE.sub("_", label.strip().lower()).strip("_")[:32] or kind
        version_id = f"v{seq:04d}_{slug}"

        prompts = dict(parent.subtask_prompts)
        if subtask_prompt_overrides:
            for k, v in subtask_prompt_overrides.items():
                if k not in SUBTASK_SPECS:
                    raise KeyError(f"Unknown subtask for prompt override: {k!r}")
                prompts[k] = v

        next_adapter = (
            None
            if clear_adapter
            else (adapter_name if adapter_name is not None else parent.adapter_name)
        )
        next_subtask_adapters = {} if clear_adapter else dict(parent.subtask_adapters)
        if subtask_adapter_overrides:
            for k, v in subtask_adapter_overrides.items():
                if k not in SUBTASK_SPECS:
                    raise KeyError(f"Unknown subtask for adapter override: {k!r}")
                next_subtask_adapters[k] = v

        next_rule_bindings = list(parent.rule_bindings)
        if rule_bindings_append:
            next_rule_bindings.extend(rule_bindings_append)

        pv = PolicyVersion(
            version_id=version_id,
            parent_version_id=parent.version_id,
            kind=kind,
            model_key=model_key or parent.model_key,
            adapter_name=next_adapter,
            subtask_adapters=next_subtask_adapters,
            rule_bindings=next_rule_bindings,
            system_prompt=(
                system_prompt if system_prompt is not None else parent.system_prompt
            ),
            subtask_prompts=prompts,
            status="candidate",
            notes=notes,
        )
        violations = pv.check_budgets()
        if enforce_budget and violations:
            raise ValueError(
                "Prompt anti-bloat budget exceeded (consider LoRA self-distillation instead): "
                + "; ".join(violations)
            )

        self._save_version(pv)
        idx["next_seq"] = seq + 1
        idx.setdefault("versions", []).append(version_id)
        self._write_index(idx)
        return pv

    def record_validation(
        self, version_id: str, summary: dict[str, Any]
    ) -> PolicyVersion:
        pv = self.get(version_id)
        pv.validation_summary = dict(summary)
        self._save_version(pv)
        return pv

    def set_status(self, version_id: str, status: str) -> PolicyVersion:
        if status not in ("candidate", "active", "rejected", "retired"):
            raise ValueError(f"Invalid status: {status!r}")
        pv = self.get(version_id)
        pv.status = status
        self._save_version(pv)
        return pv

    def promote(self, version_id: str) -> PolicyVersion:
        """Promote ``version_id`` to ``active`` and retire the previous active version."""
        idx = self._read_index()
        prev_id = idx.get("active_version_id")
        target = self.get(version_id)
        violations = target.check_budgets()
        if violations:
            raise ValueError(
                "Cannot promote version exceeding prompt budget: "
                + "; ".join(violations)
            )
        if prev_id and prev_id != version_id:
            prev = self.get(prev_id)
            if prev.status == "active":
                prev.status = "retired"
                self._save_version(prev)
        target.status = "active"
        self._save_version(target)
        idx["active_version_id"] = version_id
        self._write_index(idx)
        return target

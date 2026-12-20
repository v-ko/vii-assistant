"""Per-branch verification analysis & free-form Markdown supervisor review store.

Stores lightweight, untracked analysis artifacts alongside a ``TrajectoryArchive``
under ``<archive_dir>/analyses/<branch_slug>/``:
- ``verification.json``: atomic VLM verification results from ``verify_branch``
- ``reviews/<id>.md``: free-form Markdown reviews written by supervisors, the
  manager agent, or the human operator, with clickable trajectory references
  (``[[seq:54]]``, ``[[step:54]]``, ``[[post:54]]``, ``[[branch:...]]``, or
  ``vii-traj://<branch>#seq=<N>&subtask=<name>``).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sivkit.util import get_new_id

from assistant.visual.archive import DEFAULT_ARCHIVE_DIR

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_SHORTHAND_SEQ_RE = re.compile(r"\[\[(seq|step|post):(\d+)(?:\|([^\]]+))?\]\]", re.I)
_SHORTHAND_BRANCH_RE = re.compile(r"\[\[branch:([^\]|]+)(?:\|([^\]]+))?\]\]", re.I)
_URI_TRAJ_RE = re.compile(
    r"vii-traj://([^\s)#>\"']+)(?:#([^\s)>\"']+))?",
    re.I,
)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def branch_to_slug(branch_name: str) -> str:
    """Convert a SivKit branch name into a safe, deterministic directory name."""
    cleaned = branch_name.strip().strip("/")
    if not cleaned:
        return "_default"
    slug = _SAFE_SLUG_RE.sub("__", cleaned)
    # Guard against path-traversal tricks like ".."
    slug = slug.replace("..", "_")
    return slug[:180]


def extract_trajectory_refs(
    markdown_text: str,
    default_branch: str = "",
) -> list[dict[str, Any]]:
    """Extract structured trajectory references cited inside Markdown text.

    Supports:
    - ``[[seq:54]]``, ``[[step:54]]``, ``[[post:54]]``, optional ``|label``
    - ``[[branch:run/feed_gather/...]]``
    - ``vii-traj://<branch>#seq=<N>&subtask=<name>``
    """
    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int | None]] = set()

    for m in _SHORTHAND_SEQ_RE.finditer(markdown_text or ""):
        kind = m.group(1).lower()
        seq = int(m.group(2))
        label = (m.group(3) or f"seq {seq}").strip()
        key = (kind, default_branch, seq)
        if key not in seen:
            seen.add(key)
            refs.append(
                {
                    "kind": "post" if kind == "post" else "step",
                    "branch": default_branch,
                    "seq": seq,
                    "label": label,
                }
            )

    for m in _SHORTHAND_BRANCH_RE.finditer(markdown_text or ""):
        br = m.group(1).strip()
        label = (m.group(2) or br).strip()
        key = ("branch", br, None)
        if key not in seen:
            seen.add(key)
            refs.append({"kind": "branch", "branch": br, "seq": None, "label": label})

    for m in _URI_TRAJ_RE.finditer(markdown_text or ""):
        br = m.group(1).strip()
        frag = (m.group(2) or "").strip()
        seq: int | None = None
        subtask: str | None = None
        if frag:
            for part in frag.split("&"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    if k == "seq" and v.isdigit():
                        seq = int(v)
                    elif k == "subtask":
                        subtask = v
        kind = "step" if seq is not None else "branch"
        key = (kind, br, seq)
        if key not in seen:
            seen.add(key)
            refs.append(
                {
                    "kind": kind,
                    "branch": br,
                    "seq": seq,
                    "subtask": subtask,
                    "label": f"seq {seq}" if seq is not None else br,
                }
            )

    return refs


def _serialize_review_md(meta: dict[str, Any], body: str) -> str:
    tags = [str(t).strip() for t in (meta.get("tags") or []) if str(t).strip()]
    header_lines = [
        "---",
        f"id: {meta['id']}",
        f"branch: {meta['branch']}",
        f"title: {json.dumps(str(meta.get('title') or ''), ensure_ascii=False)}",
        f"author: {meta.get('author') or 'human'}",
        f"created_at: {meta.get('created_at') or _utc_iso()}",
        f"updated_at: {meta.get('updated_at') or _utc_iso()}",
        f"tags: {json.dumps(tags, ensure_ascii=False)}",
        "---",
        "",
    ]
    return "\n".join(header_lines) + (body.rstrip() + "\n" if body.strip() else "")


def _parse_review_md(
    raw: str, fallback_id: str, fallback_branch: str
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": fallback_id,
        "branch": fallback_branch,
        "title": "Untitled Review",
        "author": "human",
        "created_at": "",
        "updated_at": "",
        "tags": [],
    }
    body = raw
    if raw.startswith("---\n"):
        end_idx = raw.find("\n---\n", 4)
        if end_idx != -1:
            fm = raw[4:end_idx]
            body = raw[end_idx + 5 :].lstrip("\n")
            for line in fm.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k in ("id", "branch", "author", "created_at", "updated_at"):
                    meta[k] = v.strip('"')
                elif k == "title":
                    try:
                        parsed = json.loads(v)
                        meta["title"] = str(parsed)
                    except Exception:  # noqa: BLE001
                        meta["title"] = v.strip('"')
                elif k == "tags":
                    try:
                        parsed = json.loads(v)
                        if isinstance(parsed, list):
                            meta["tags"] = [str(t) for t in parsed if str(t).strip()]
                    except Exception:  # noqa: BLE001
                        meta["tags"] = [
                            t.strip() for t in v.strip("[]").split(",") if t.strip()
                        ]
    refs = extract_trajectory_refs(body, default_branch=meta["branch"])
    return {**meta, "body": body, "refs": refs}


class AnalysisStore:
    """File-backed store for per-branch verification reports and Markdown reviews."""

    def __init__(self, archive_dir: str | Path = DEFAULT_ARCHIVE_DIR) -> None:
        self.archive_dir = Path(archive_dir)
        self.root = self.archive_dir / "analyses"

    def _branch_dir(self, branch_name: str, *, create: bool = False) -> Path:
        d = self.root / branch_to_slug(branch_name)
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def _reviews_dir(self, branch_name: str, *, create: bool = False) -> Path:
        d = self._branch_dir(branch_name, create=create) / "reviews"
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def save_verification(self, branch_name: str, report: dict[str, Any]) -> Path:
        """Persist a ``verify_branch`` report JSON for ``branch_name``."""
        bdir = self._branch_dir(branch_name, create=True)
        payload = dict(report)
        payload.setdefault("branch", branch_name)
        payload["saved_at"] = _utc_iso()
        target = bdir / "verification.json"
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target

    def load_verification(self, branch_name: str) -> dict[str, Any] | None:
        target = self._branch_dir(branch_name) / "verification.json"
        if not target.is_file():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001
            return None

    def list_reviews(self, branch_name: str) -> list[dict[str, Any]]:
        rdir = self._reviews_dir(branch_name)
        if not rdir.is_dir():
            return []
        reviews: list[dict[str, Any]] = []
        for path in sorted(rdir.glob("*.md")):
            try:
                raw = path.read_text(encoding="utf-8")
                reviews.append(_parse_review_md(raw, path.stem, branch_name))
            except Exception:  # noqa: BLE001
                continue
        reviews.sort(
            key=lambda r: (r.get("updated_at") or r.get("created_at") or "", r["id"]),
            reverse=True,
        )
        return reviews

    def save_review(
        self,
        branch_name: str,
        *,
        title: str,
        body: str,
        author: str = "human",
        tags: list[str] | None = None,
        review_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or update a free-form Markdown review for ``branch_name``."""
        rdir = self._reviews_dir(branch_name, create=True)
        now = _utc_iso()
        rid = (
            re.sub(r"[^a-zA-Z0-9_-]+", "", review_id or "")[:40]
            or f"rev_{get_new_id()[:10]}"
        )
        path = rdir / f"{rid}.md"
        created_at = now
        if path.is_file():
            try:
                prev = _parse_review_md(
                    path.read_text(encoding="utf-8"), rid, branch_name
                )
                created_at = prev.get("created_at") or now
            except Exception:  # noqa: BLE001
                pass

        meta = {
            "id": rid,
            "branch": branch_name,
            "title": (title or "Supervisor Review").strip(),
            "author": (author or "human").strip(),
            "created_at": created_at,
            "updated_at": now,
            "tags": [str(t).strip() for t in (tags or []) if str(t).strip()],
        }
        path.write_text(_serialize_review_md(meta, body), encoding="utf-8")
        return {
            **meta,
            "body": body.rstrip() + "\n" if body.strip() else "",
            "refs": extract_trajectory_refs(body, default_branch=branch_name),
        }

    def delete_review(self, branch_name: str, review_id: str) -> bool:
        rid = re.sub(r"[^a-zA-Z0-9_-]+", "", review_id or "")[:40]
        if not rid:
            return False
        path = self._reviews_dir(branch_name) / f"{rid}.md"
        if path.is_file():
            path.unlink()
            return True
        return False

    def branch_summaries(self) -> dict[str, dict[str, Any]]:
        """Return lightweight verification + review counts keyed by branch name."""
        if not self.root.is_dir():
            return {}
        out: dict[str, dict[str, Any]] = {}
        for bdir in self.root.iterdir():
            if not bdir.is_dir():
                continue
            branch_name = ""
            ver_path = bdir / "verification.json"
            ver_summary: dict[str, Any] = {
                "has_verification": False,
                "flagged_count": 0,
                "silent_count": 0,
                "vlm_clean_rate": None,
                "review_count": 0,
            }
            if ver_path.is_file():
                try:
                    data = json.loads(ver_path.read_text(encoding="utf-8"))
                    branch_name = str(data.get("branch") or "")
                    ver_summary["has_verification"] = True
                    ver_summary["flagged_count"] = int(
                        data.get("posts_with_vlm_mistakes", 0)
                    )
                    ver_summary["silent_count"] = int(
                        data.get("silent_misses_caught", 0)
                    )
                    ver_summary["vlm_clean_rate"] = data.get("vlm_clean_rate")
                except Exception:  # noqa: BLE001
                    pass
            rdir = bdir / "reviews"
            if rdir.is_dir():
                md_files = list(rdir.glob("*.md"))
                ver_summary["review_count"] = len(md_files)
                if not branch_name and md_files:
                    try:
                        parsed = _parse_review_md(
                            md_files[0].read_text(encoding="utf-8"),
                            md_files[0].stem,
                            "",
                        )
                        branch_name = str(parsed.get("branch") or "")
                    except Exception:  # noqa: BLE001
                        pass
            if branch_name:
                out[branch_name] = ver_summary
        return out

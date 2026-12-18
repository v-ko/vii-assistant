"""Bridge for persisting extracted visual posts locally and pushing to Curator.

Supports Curator's Integrations API (auto-registers integration ``vii-visual``,
ensures/accepts the target feed under folder ``Vii Visual``, uploads cropped
media blobs via ``POST /files``, and upserts items with ``entry_id = post_key``
for cross-run deduplication), plus a durable offline outbox queue when Curator
is not running at scrape time.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import re
from pathlib import Path
from typing import Any

import httpx

from assistant.curator_client import CURATOR_SERVER_URL, push_item
from assistant.visual.models import (
    ExtractedPost,
    extract_post_id_from_url,
    is_ad_label_text,
    parse_relative_posted_at,
    parse_vote_count,
)

log = logging.getLogger(__name__)

DEFAULT_OUTBOX_PATH = (
    Path.home() / ".local" / "share" / "vii-assistant" / "curator_outbox.jsonl"
)
INTEGRATION_NAME = "vii-visual"


_SUBREDDIT_RE = re.compile(r"^/?r/([A-Za-z0-9_]+)$", re.IGNORECASE)
_REDDIT_URL_SUB_RE = re.compile(r"reddit\.com/r/([A-Za-z0-9_]+)", re.IGNORECASE)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "feed"


def _extract_reddit_identity(
    author: str, url: str, extra: dict[str, Any]
) -> tuple[str, str]:
    """Split a Reddit post's subreddit (`r/...`) and distinct username author."""
    raw_sub = str(extra.get("subreddit") or "").strip()
    subreddit = ""
    if raw_sub:
        m = _SUBREDDIT_RE.match(raw_sub)
        subreddit = (
            f"r/{m.group(1)}"
            if m
            else (raw_sub if raw_sub.startswith("r/") else f"r/{raw_sub}")
        )

    clean_author = author
    if clean_author:
        m = _SUBREDDIT_RE.match(clean_author)
        if m:
            if not subreddit:
                subreddit = f"r/{m.group(1)}"
            clean_author = ""

    if not subreddit and url:
        m = _REDDIT_URL_SUB_RE.search(url)
        if m:
            subreddit = f"r/{m.group(1)}"

    return subreddit, clean_author


class CuratorBridge:
    """Writes extracted posts locally, pushes to Curator, and queues offline items."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        feed_name: str | None = None,
        push_enabled: bool = False,
        curator_url: str = CURATOR_SERVER_URL,
        outbox_path: str | Path = DEFAULT_OUTBOX_PATH,
        use_integrations_api: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.posts_jsonl = self.output_dir / "posts.jsonl"
        self.feed_name = feed_name
        self.push_enabled = push_enabled
        self.curator_url = curator_url.rstrip("/")
        self.outbox_path = Path(outbox_path)
        self.use_integrations_api = use_integrations_api
        self._ensured_feeds: set[str] = set()

    def _resolve_media_crops(
        self, post_dict: dict[str, Any], blob_root: Path | None
    ) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
        crops = post_dict.get("media_crops") or []
        resolved: list[tuple[Path, dict[str, Any]]] = []
        missing: list[str] = []
        for crop in crops:
            if not isinstance(crop, dict):
                continue
            rel = crop.get("blob_path") or ""
            if not rel:
                continue
            p = Path(rel)
            if not p.is_absolute() and blob_root is not None:
                p = blob_root / p
            if p.is_file():
                resolved.append((p, crop))
            else:
                missing.append(str(p))
        return resolved, missing

    def _resolve_primary_image_path(
        self, post_dict: dict[str, Any], blob_root: Path | None
    ) -> Path | None:
        resolved, _missing = self._resolve_media_crops(post_dict, blob_root)
        return resolved[0][0] if resolved else None

    async def _ensure_integration_feed(
        self, client: httpx.AsyncClient, feed_key: str, feed_title: str
    ) -> None:
        if feed_key in self._ensured_feeds:
            return
        proposal_payload = {
            "feed_key": feed_key,
            "name": feed_title,
            "folder": "Vii Visual",
            "description": f"Visually gathered {feed_title} feed from Vii Visual Assistant.",
        }
        r = await client.post(
            f"{self.curator_url}/integrations/register",
            json={
                "name": INTEGRATION_NAME,
                "title": "Vii Visual Assistant",
                "description": "Screenshot-only social feed extractor.",
                "proposals": [proposal_payload],
            },
        )
        r.raise_for_status()
        # Accept proposal idempotently so the feed is created immediately
        proposal_id = f"{INTEGRATION_NAME}:{feed_key}"
        acc = await client.post(
            f"{self.curator_url}/integrations/proposals/{proposal_id}/accept"
        )
        if acc.status_code not in (200, 404):
            acc.raise_for_status()
        self._ensured_feeds.add(feed_key)

    async def _upload_media_blob(
        self, client: httpx.AsyncClient, img_path: Path
    ) -> str:
        content_type = mimetypes.guess_type(img_path.name)[0] or "image/png"
        resp = await client.post(
            f"{self.curator_url}/files",
            content=img_path.read_bytes(),
            headers={"Content-Type": content_type},
        )
        resp.raise_for_status()
        uploaded = resp.json().get("path")
        if not isinstance(uploaded, str) or not uploaded:
            raise RuntimeError(f"Curator /files returned no path for {img_path}")
        return uploaded

    def _build_curator_item(
        self,
        post_dict: dict[str, Any],
        *,
        uploaded_image_path: str | None = None,
        uploaded_image_paths: list[str] | None = None,
        media_dimensions: list[dict[str, int]] | None = None,
        image_b64: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        raw_author = str(post_dict.get("author") or "").strip()
        title = str(post_dict.get("title") or "").strip()
        body = str(post_dict.get("body_text") or "").strip()
        ts = str(post_dict.get("timestamp_text") or "").strip()
        url = str(post_dict.get("url") or "").strip()
        platform = str(post_dict.get("platform") or "").strip()
        extra = dict(post_dict.get("extra") or {})

        is_ad = bool(post_dict.get("is_ad", False))
        if is_ad_label_text(ts):
            is_ad = True
            ts = ""

        posted_at = str(post_dict.get("posted_at") or "").strip()
        if not posted_at and not is_ad and ts:
            posted_at = parse_relative_posted_at(ts)

        post_id = str(post_dict.get("post_id") or "").strip()
        if not post_id and url:
            post_id = extract_post_id_from_url(url, platform=platform)

        vote_label, parsed_vote_num = parse_vote_count(post_dict.get("vote_count"))
        vote_num = (
            post_dict.get("vote_count_num")
            if isinstance(post_dict.get("vote_count_num"), int)
            else parsed_vote_num
        )

        subreddit = ""
        author = raw_author
        if platform.lower() == "reddit" or _SUBREDDIT_RE.match(raw_author):
            subreddit, author = _extract_reddit_identity(raw_author, url, extra)

        fallback_label = author or subreddit
        display_title = title or (
            f"{fallback_label}: {body[:72]}"
            if fallback_label and body
            else (body[:72] or fallback_label or "Visual Post")
        )

        content: dict[str, Any] = {
            "title": display_title,
        }
        if body:
            content["text"] = body
        if url:
            content["url"] = url

        paths = list(uploaded_image_paths or [])
        if uploaded_image_path and uploaded_image_path not in paths:
            paths.insert(0, uploaded_image_path)
        if paths:
            content["image"] = paths[0]
            if len(paths) > 1:
                content["images"] = paths
        elif image_b64:
            content["image_b64"] = image_b64

        metadata: dict[str, Any] = {
            "platform": platform,
            "source_name": post_dict.get("source_name", ""),
            "author": author,
            "timestamp_text": ts,
            "is_ad": is_ad,
            "post_key": post_dict.get("post_key", ""),
            "confidence": post_dict.get("confidence", 1.0),
            "media_count": len(post_dict.get("media_crops") or []),
            "kind": f"{platform or 'social'}_post",
            "text_format": "plain",
            **extra,
        }
        if posted_at:
            metadata["posted_at"] = posted_at
            metadata["published"] = posted_at
        if post_id:
            metadata["post_id"] = post_id
        if vote_label:
            metadata["vote_count"] = vote_label
        if vote_num is not None:
            metadata["vote_count_num"] = vote_num
        if subreddit:
            metadata["subreddit"] = subreddit
        if media_dimensions:
            metadata["media_dimensions"] = media_dimensions
        return content, metadata

    async def _push_record_now(
        self,
        post_dict: dict[str, Any],
        *,
        feed_name: str,
        blob_root: Path | None,
    ) -> dict[str, Any]:
        resolved_crops, missing_crops = self._resolve_media_crops(post_dict, blob_root)
        if missing_crops:
            return {
                "status": "error",
                "error_message": f"Missing media crop files: {', '.join(missing_crops)}",
            }

        if not self.use_integrations_api:
            img_path = resolved_crops[0][0] if resolved_crops else None
            img_b64 = (
                base64.b64encode(img_path.read_bytes()).decode("ascii")
                if img_path is not None
                else None
            )
            content, metadata = self._build_curator_item(post_dict, image_b64=img_b64)
            return await push_item(feed_name, content, metadata)

        feed_key = _slugify(feed_name)
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                await self._ensure_integration_feed(client, feed_key, feed_name)
                uploaded_paths: list[str] = []
                media_dimensions: list[dict[str, int]] = []
                for img_path, crop in resolved_crops:
                    uploaded_rel = await self._upload_media_blob(client, img_path)
                    uploaded_paths.append(uploaded_rel)
                    w = int(crop.get("width") or 0)
                    h = int(crop.get("height") or 0)
                    if w > 0 and h > 0:
                        media_dimensions.append({"width": w, "height": h})
                dims_to_store = (
                    media_dimensions
                    if len(media_dimensions) == len(uploaded_paths) and media_dimensions
                    else None
                )
                content, metadata = self._build_curator_item(
                    post_dict,
                    uploaded_image_paths=uploaded_paths or None,
                    media_dimensions=dims_to_store,
                )
                entry_id = (
                    f"{metadata['platform'].lower() or 'post'}:{metadata['post_id']}"
                    if metadata.get("post_id")
                    else (post_dict.get("post_key") or None)
                )
                resp = await client.post(
                    f"{self.curator_url}/integrations/{INTEGRATION_NAME}/feeds/{feed_key}/items",
                    json={
                        "items": [
                            {
                                "entry_id": entry_id,
                                "content": content,
                                "metadata": metadata,
                            }
                        ],
                        "update_existing": False,
                    },
                )
                resp.raise_for_status()
                return {"status": "ok", **resp.json()}
        except httpx.ConnectError:
            return {"status": "offline", "error_message": "curator server unreachable"}
        except Exception as exc:  # noqa: BLE001
            log.warning("Curator integration push failed: %s", exc)
            return {"status": "error", "error_message": str(exc)}

    def _enqueue_outbox(
        self, post_dict: dict[str, Any], *, feed_name: str, blob_root: Path | None
    ) -> None:
        self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "feed_name": feed_name,
            "blob_root": str(blob_root) if blob_root is not None else "",
            "post": post_dict,
        }
        with self.outbox_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    async def flush_outbox(self) -> dict[str, int]:
        """Push any queued offline outbox items once Curator is reachable."""
        if not self.outbox_path.is_file():
            return {"pushed": 0, "remaining": 0}
        lines = [
            l
            for l in self.outbox_path.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        if not lines:
            return {"pushed": 0, "remaining": 0}

        remaining: list[str] = []
        pushed = 0
        for idx, line in enumerate(lines):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            broot = Path(entry["blob_root"]) if entry.get("blob_root") else None
            res = await self._push_record_now(
                entry["post"], feed_name=entry["feed_name"], blob_root=broot
            )
            if res.get("status") == "ok":
                pushed += 1
            elif res.get("status") == "offline":
                # Keep this and all subsequent lines without hammering a downed server
                remaining.extend(lines[idx:])
                break
            else:
                remaining.append(line)

        if remaining:
            self.outbox_path.write_text("\n".join(remaining) + "\n", encoding="utf-8")
        else:
            self.outbox_path.unlink(missing_ok=True)
        return {"pushed": pushed, "remaining": len(remaining)}

    async def emit_post(
        self,
        post: ExtractedPost,
        *,
        blob_root: Path | None = None,
    ) -> dict[str, Any]:
        """Record ``post`` locally and push to Curator (or queue in outbox if offline)."""
        record = post.to_dict()
        with self.posts_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        if not self.push_enabled or not self.feed_name:
            return {"local": "ok", "curator": "skipped"}

        res = await self._push_record_now(
            record, feed_name=self.feed_name, blob_root=blob_root
        )
        if res.get("status") != "ok":
            self._enqueue_outbox(record, feed_name=self.feed_name, blob_root=blob_root)
            res["queued_in_outbox"] = True
        return {"local": "ok", "curator": res}

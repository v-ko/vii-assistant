"""Live Agent Vision inspector dashboard, annotated overlay renderer, and human alert bridge.

Supports both standalone serving (``vii-visual serve-inspector`` / ``run-feed`` on :8765)
and embedded mounting inside Vii's desktop server (``/agent-vision/`` on :51177), with:
- Above-the-fold screenshot viewport + pixel-aligned SVG tool-call visualizations
- Interactive timeline slider with colored event ticks and live-tail lock
- Slide-over Extracted Posts drawer (with jump-to-step, ad badge, votes, media crops)
- Seamless live upstream proxy when mounted inside Vii while a CLI scrape runs on :8765
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import secrets
import shutil
import subprocess
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Header, Response
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageDraw
from pydantic import BaseModel

from assistant.visual.analysis_store import AnalysisStore
from assistant.visual.archive import DEFAULT_ARCHIVE_DIR, TrajectoryArchive
from assistant.visual.models import (
    CapturedFrame,
    DetectedPostRegion,
    ExtractedPost,
    PageStateAssessment,
    ScrollEstimate,
)
from assistant.visual.subtasks import extract_json_obj as extract_json_object
from assistant.visual.verifier import MISTAKE_CATALOG, VERIFIER_CATALOG

log = logging.getLogger(__name__)


def send_desktop_alert(title: str, body: str) -> None:
    """Best-effort Linux desktop notification (notify-send) + terminal bell.

    Set ``VII_DISABLE_DESKTOP_ALERTS=1`` to silence desktop notifications.
    """
    if os.environ.get("VII_DISABLE_DESKTOP_ALERTS") == "1":
        return
    try:
        print("\a", end="", flush=True)
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("notify-send"):
        try:
            subprocess.Popen(
                ["notify-send", "-u", "critical", title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("notify-send failed: %s", exc)


def render_annotated_frame(
    frame: CapturedFrame,
    *,
    assessment: PageStateAssessment | None = None,
    regions: list[DetectedPostRegion] | None = None,
    media_boxes_0_1000: list[tuple[int, int, int, int]] | None = None,
    scroll_estimate: ScrollEstimate | None = None,
) -> bytes:
    """Render an archival/live Agent Vision PNG with bboxes and gate telemetry."""
    img = frame.to_pil()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    # Subtle 0..1000 vertical ruler ticks on right edge for visual debugging
    for y_grid in range(0, 1001, 100):
        py = int(round(y_grid / 1000.0 * (h - 1)))
        draw.line([(w - 18, py), (w, py)], fill=(120, 140, 170), width=1)
        if y_grid < 1000:
            draw.text((w - 44, py + 2), str(y_grid), fill=(150, 170, 200))

    for idx, reg in enumerate(regions or []):
        x1, y1, x2, y2 = frame.grid_0_1000_to_raw_bbox(reg.bbox_0_1000)
        color = (59, 130, 246) if reg.completeness == "complete" else (245, 158, 11)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"P{idx + 1} ({reg.completeness})"
        draw.rectangle([x1, max(0, y1 - 18), x1 + len(label) * 7 + 8, y1], fill=color)
        draw.text((x1 + 4, max(0, y1 - 15)), label, fill=(255, 255, 255))

    for mb in media_boxes_0_1000 or []:
        mx1, my1, mx2, my2 = frame.grid_0_1000_to_raw_bbox(mb)
        draw.rectangle([mx1, my1, mx2, my2], outline=(34, 197, 94), width=3)

    if assessment is not None:
        is_ok = assessment.is_actionable()
        bg = (22, 101, 52) if is_ok else (185, 28, 28)
        status_txt = f"GATE: {assessment.state.value} ({assessment.confidence:.2f}) | {assessment.reason[:70]}"
        if scroll_estimate is not None:
            status_txt += (
                f" | scroll={scroll_estimate.status} dy={scroll_estimate.dy_px}px"
            )
        draw.rectangle([0, 0, w, 24], fill=bg)
        draw.text((8, 5), status_txt, fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _valid_bbox(raw: Any) -> list[int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            x1, y1, x2, y2 = (int(round(float(v))) for v in raw)
            if x2 > x1 and y2 > y1:
                return [
                    max(0, min(1000, x1)),
                    max(0, min(1000, y1)),
                    max(0, min(1000, x2)),
                    max(0, min(1000, y2)),
                ]
        except Exception:  # noqa: BLE001
            return None
    return None


def build_tool_viz(
    name: str,
    arguments: dict[str, Any] | str | None = None,
    result_text: str = "",
    assistant_text: str = "",
) -> dict[str, Any]:
    """Derive structured SVG overlay primitives from a trajectory tool call + VLM reply."""
    args: dict[str, Any]
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            args = parsed if isinstance(parsed, dict) else {}
        except Exception:  # noqa: BLE001
            args = {}
    elif isinstance(arguments, dict):
        args = arguments
    else:
        args = {}

    parsed_reply = extract_json_object(assistant_text) if assistant_text else None
    viz: dict[str, Any] = {
        "kind": "other",
        "category": "other",
        "boxes": [],
        "point": None,
        "scroll": None,
        "gate": None,
        "key": None,
        "badges": [],
        "post_preview": None,
    }

    if name == "assess_page_state":
        viz["kind"] = "gate"
        viz["category"] = "vlm"
        if isinstance(parsed_reply, dict):
            st = str(parsed_reply.get("state", "unknown"))
            conf = float(parsed_reply.get("confidence", 0.0) or 0.0)
            reason = str(parsed_reply.get("reason", ""))
            actionable = st in ("feed_ready", "modal_popup", "notifications_ready")
            viz["gate"] = {
                "state": st,
                "confidence": round(conf, 2),
                "actionable": actionable,
                "reason": reason,
            }
            sb = _valid_bbox(parsed_reply.get("suggested_action_bbox"))
            if sb:
                viz["boxes"].append(
                    {
                        "bbox": sb,
                        "label": "dismiss",
                        "color": "#f59e0b",
                        "dashed": True,
                    }
                )
        return viz

    if name == "detect_visible_posts":
        viz["kind"] = "detect"
        viz["category"] = "vlm"
        posts = (
            parsed_reply.get("posts", [])
            if isinstance(parsed_reply, dict)
            and isinstance(parsed_reply.get("posts"), list)
            else []
        )
        for idx, item in enumerate(posts):
            if not isinstance(item, dict):
                continue
            bb = _valid_bbox(item.get("bbox"))
            if not bb:
                continue
            comp = str(item.get("completeness", "complete"))
            color = "#3b82f6" if comp == "complete" else "#f59e0b"
            viz["boxes"].append(
                {
                    "bbox": bb,
                    "label": f"P{idx + 1} · {comp}",
                    "color": color,
                    "dashed": comp != "complete",
                }
            )
        return viz

    if name == "extract_post":
        viz["kind"] = "extract"
        viz["category"] = "extract"
        post_bb = _valid_bbox(
            args.get("post_bbox") or args.get("bbox_0_1000") or args.get("bbox")
        )
        if post_bb:
            viz["boxes"].append(
                {
                    "bbox": post_bb,
                    "label": "extract crop",
                    "color": "#a855f7",
                    "dashed": False,
                }
            )

        def _project_from_crop(inner_bb: list[int]) -> list[int]:
            if not post_bb:
                return inner_bb
            bx1, by1, bx2, by2 = post_bb
            bw = bx2 - bx1
            bh = by2 - by1
            return [
                max(0, min(1000, int(round(bx1 + (inner_bb[0] / 1000.0) * bw)))),
                max(0, min(1000, int(round(by1 + (inner_bb[1] / 1000.0) * bh)))),
                max(0, min(1000, int(round(bx1 + (inner_bb[2] / 1000.0) * bw)))),
                max(0, min(1000, int(round(by1 + (inner_bb[3] / 1000.0) * bh)))),
            ]

        if isinstance(parsed_reply, dict):
            tb = _valid_bbox(parsed_reply.get("title_bbox"))
            if tb:
                viz["boxes"].append(
                    {
                        "bbox": _project_from_crop(tb),
                        "label": "title",
                        "color": "#10b981",
                        "dashed": False,
                    }
                )
            for idx, mb_raw in enumerate(parsed_reply.get("media_bboxes") or []):
                mb = _valid_bbox(mb_raw)
                if mb:
                    viz["boxes"].append(
                        {
                            "bbox": _project_from_crop(mb),
                            "label": f"media {idx + 1}",
                            "color": "#22c55e",
                            "dashed": True,
                        }
                    )
            is_ad = bool(parsed_reply.get("is_ad", False))
            votes = str(parsed_reply.get("vote_count") or "")
            author = str(parsed_reply.get("author") or "")
            if is_ad:
                viz["badges"].append({"text": "Promoted", "tone": "warn"})
            if votes:
                viz["badges"].append({"text": f"▲ {votes}", "tone": "info"})
            if author:
                viz["badges"].append({"text": author, "tone": "neutral"})
            viz["post_preview"] = {
                "author": author,
                "title": str(parsed_reply.get("title") or ""),
                "body_text": str(parsed_reply.get("body_text") or ""),
                "timestamp_text": str(parsed_reply.get("timestamp_text") or ""),
                "is_ad": is_ad,
                "vote_count": votes,
                "post_url": str(args.get("post_url") or ""),
                "post_id": str(args.get("post_id") or ""),
                "bbox_0_1000": post_bb,
            }
        return viz

    if name == "plan_frame_action":
        viz["kind"] = "planner"
        viz["category"] = "planner"
        act = (
            parsed_reply
            if isinstance(parsed_reply, dict)
            else (args if isinstance(args, dict) else {})
        )
        action_name = str(act.get("action") or args.get("action") or "").lower()
        if action_name == "extract":
            bb = _valid_bbox(act.get("bbox") or args.get("bbox"))
            if bb:
                viz["boxes"].append(
                    {
                        "bbox": bb,
                        "label": "planner: extract",
                        "color": "#f59e0b",
                        "dashed": False,
                    }
                )
        elif action_name == "scroll":
            ay = act.get("anchor_y", args.get("anchor_y"))
            ty = act.get("target_y", args.get("target_y"))
            direction = str(act.get("direction") or args.get("direction") or "down")
            if ay is not None and ty is not None:
                try:
                    ay = max(0, min(1000, int(round(float(ay)))))
                    ty = max(0, min(1000, int(round(float(ty)))))
                    direction = "down" if ay >= ty else "up"
                except Exception:  # noqa: BLE001
                    ay, ty = None, None
            viz["scroll"] = {
                "direction": direction,
                "fraction": float(act.get("fraction") or args.get("fraction") or 0.40),
                "anchor_y": ay,
                "target_y": ty,
                "dy_px": None,
                "status": "planned",
            }
        elif action_name == "click":
            pt = act.get("point") or act.get("xy")
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                try:
                    viz["point"] = {
                        "x": max(0, min(1000, int(round(float(pt[0]))))),
                        "y": max(0, min(1000, int(round(float(pt[1]))))),
                        "label": "click",
                    }
                except Exception:  # noqa: BLE001
                    pass
        elif action_name == "press_key":
            viz["key"] = str(act.get("key") or "Escape")
        elif action_name == "done":
            viz["badges"].append(
                {
                    "text": f"done: {str(act.get('reason', 'complete'))[:40]}",
                    "tone": "ok",
                }
            )
        return viz

    if name in ("scroll", "visual_scroll", "scroll_with_odometry", "calibrated_scroll"):
        viz["kind"] = "scroll"
        viz["category"] = "action"
        dy_px = args.get("dy_px")
        direction = str(args.get("direction") or "down")
        status = str(args.get("status") or "")
        if dy_px is None and "dy=" in result_text:
            try:
                seg = result_text.split("dy=")[1].split("px")[0].strip()
                dy_px = int(float(seg))
            except Exception:  # noqa: BLE001
                dy_px = None
        if not status and result_text:
            status = result_text.split(" ")[0].strip()
        viz["scroll"] = {
            "direction": direction,
            "dy_px": dy_px,
            "fraction": args.get("fraction"),
            "anchor_y": args.get("anchor_y"),
            "target_y": args.get("target_y"),
            "status": status or "moved",
        }
        return viz

    if name in ("click", "hover_link_url", "locate_element"):
        viz["kind"] = "click" if name != "hover_link_url" else "hover"
        viz["category"] = "action"
        px = args.get("x_0_1000", args.get("x"))
        py = args.get("y_0_1000", args.get("y"))
        if px is None and isinstance(parsed_reply, dict):
            bb = _valid_bbox(parsed_reply.get("bbox"))
            if bb:
                viz["boxes"].append(
                    {
                        "bbox": bb,
                        "label": str(args.get("target") or "target"),
                        "color": "#06b6d4",
                        "dashed": False,
                    }
                )
                px = (bb[0] + bb[2]) // 2
                py = (bb[1] + bb[3]) // 2
        if px is not None and py is not None:
            try:
                viz["point"] = {
                    "x": max(0, min(1000, int(round(float(px))))),
                    "y": max(0, min(1000, int(round(float(py))))),
                    "label": (
                        "hover link"
                        if name == "hover_link_url"
                        else (result_text[:36] if name == "locate_element" else "click")
                    ),
                }
            except Exception:  # noqa: BLE001
                pass
        return viz

    if name in ("press_key", "dismiss_modal"):
        viz["kind"] = "key"
        viz["category"] = "action"
        viz["key"] = str(args.get("key") or "Escape")
        return viz

    if name in ("stall_warning", "stall_escalated", "live_supervision"):
        viz["kind"] = "alert"
        viz["category"] = "alert"
        viz["badges"].append({"text": name.replace("_", " "), "tone": "err"})
        return viz

    return viz


@dataclass
class AgentVisionState:
    """In-memory live state shared between a running workflow and the inspector HTTP UI."""

    workflow: str = ""
    branch: str = ""
    model_key: str = ""
    mode: str = "simple"
    status: str = "idle"  # idle | running | paused_for_human | done | error
    human_alert: dict[str, Any] | None = None
    latest_overlay_png: bytes = b""
    latest_raw_png: bytes = b""
    latest_assessment: dict[str, Any] | None = None
    latest_scroll: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    posts: list[dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)
    resume_event: asyncio.Event = field(default_factory=asyncio.Event)
    api_token: str = field(default_factory=lambda: secrets.token_urlsafe(18))
    _loop: asyncio.AbstractEventLoop | None = field(default=None, repr=False)
    pending_supervision: dict[str, Any] | None = None
    _supervision_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _supervision_decision: dict[str, Any] | None = field(default=None, repr=False)
    _frame_ring: OrderedDict[int, bytes] = field(
        default_factory=OrderedDict, repr=False
    )
    _frame_counter: int = field(default=0, repr=False)
    _max_live_frames: int = 120

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the workflow's event loop so cross-thread Resume wakes it safely."""
        self._loop = loop

    def _store_live_frame(self, png_bytes: bytes) -> int:
        self._frame_counter += 1
        fid = self._frame_counter
        self._frame_ring[fid] = png_bytes
        while len(self._frame_ring) > self._max_live_frames:
            self._frame_ring.popitem(last=False)
        return fid

    def get_live_frame(self, frame_id: int) -> bytes | None:
        return self._frame_ring.get(frame_id)

    async def await_supervision_decision(
        self, payload: dict[str, Any], *, timeout_s: float = 120.0
    ) -> dict[str, Any] | None:
        """Block the workflow until an external supervisor resolves ``payload`` or times out."""
        self._supervision_decision = None
        self._supervision_event.clear()
        self.pending_supervision = dict(payload)
        self.updated_at = time.time()
        try:
            await asyncio.wait_for(self._supervision_event.wait(), timeout=timeout_s)
            return self._supervision_decision
        except asyncio.TimeoutError:
            return None
        finally:
            self.pending_supervision = None
            self.updated_at = time.time()

    def resolve_supervision_decision(self, decision: dict[str, Any]) -> bool:
        """Thread-safely deliver a supervisor's decision and wake the blocked workflow."""
        if self.pending_supervision is None:
            return False
        self._supervision_decision = dict(decision)
        self.updated_at = time.time()
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._supervision_event.set)
        else:
            self._supervision_event.set()
        return True

    def update_frame(
        self,
        frame: CapturedFrame,
        *,
        assessment: PageStateAssessment | None = None,
        regions: list[DetectedPostRegion] | None = None,
        media_boxes: list[tuple[int, int, int, int]] | None = None,
        scroll_estimate: ScrollEstimate | None = None,
    ) -> bytes:
        png = render_annotated_frame(
            frame,
            assessment=assessment,
            regions=regions,
            media_boxes_0_1000=media_boxes,
            scroll_estimate=scroll_estimate,
        )
        self.latest_raw_png = frame.png_bytes
        self.latest_overlay_png = png
        self._store_live_frame(frame.png_bytes)
        if assessment is not None:
            self.latest_assessment = assessment.to_dict()
        if scroll_estimate is not None:
            self.latest_scroll = scroll_estimate.to_dict()
        self.updated_at = time.time()
        return png

    def raise_human_alert(self, assessment: PageStateAssessment) -> None:
        self.status = "paused_for_human"
        self.resume_event.clear()
        self.human_alert = {
            "state": assessment.state.value,
            "confidence": assessment.confidence,
            "reason": assessment.reason,
            "timestamp": time.time(),
        }
        self.updated_at = time.time()
        send_desktop_alert(
            f"Vii Visual Assistant paused: {assessment.state.value}",
            assessment.reason or "Human action required (CAPTCHA / login / check).",
        )

    def clear_human_alert_and_resume(self) -> None:
        self.human_alert = None
        if self.status == "paused_for_human":
            self.status = "running"
        self.updated_at = time.time()
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self.resume_event.set)
        else:
            self.resume_event.set()

    def add_post(self, post: ExtractedPost, *, step_index: int | None = None) -> None:
        d = post.to_dict()
        d["step_index"] = (
            step_index if step_index is not None else max(0, len(self.steps) - 1)
        )
        self.posts.append(d)
        self.updated_at = time.time()

    def add_step(
        self,
        step_summary: dict[str, Any],
        *,
        frame_png: bytes | None = None,
    ) -> None:
        entry = dict(step_summary)
        name = str(entry.get("name", ""))
        args = entry.get("arguments")
        result_text = str(entry.get("result_text") or entry.get("summary") or "")
        assistant_text = str(entry.get("assistant_text") or "")
        if "tool_viz" not in entry:
            entry["tool_viz"] = build_tool_viz(
                name,
                arguments=args,
                result_text=result_text,
                assistant_text=assistant_text,
            )
        if frame_png:
            entry["frame_id"] = self._store_live_frame(frame_png)
        elif "frame_id" not in entry and self._frame_counter > 0:
            entry["frame_id"] = self._frame_counter
        entry.setdefault("timestamp", time.time())
        self.steps.append(entry)
        self.updated_at = time.time()


class ReviewPayload(BaseModel):
    branch: str
    target_id: str
    verdict: str
    correction: str | None = None
    reward: float | None = None


class SupervisionDecisionPayload(BaseModel):
    action: str = "approve"  # approve | retry_privileged | reject_skip
    privileged_hint: str = ""
    mask_bbox_0_1000: list[int] | None = None
    note: str = ""


class MarkdownReviewPayload(BaseModel):
    branch: str
    title: str
    body: str
    author: str = "human"
    tags: list[str] = []
    review_id: str | None = None


_DASHBOARD_HTML = """<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Vii Agent Vision</title>
  <style>
    :root, html[data-theme="dark"] {
      --bg: #0f131a;
      --surface: #161c26;
      --surface-2: #11161f;
      --border: #263042;
      --text: #e5eaf2;
      --muted: #8fa0b8;
      --accent: #4f8ef7;
      --accent-soft: rgba(79, 142, 247, 0.16);
      --warn: #f59e0b;
      --warn-soft: rgba(245, 158, 11, 0.16);
      --ok: #22c55e;
      --err: #ef4444;
      --purple: #a855f7;
      --teal: #14b8a6;
      --stage-bg: #090c11;
    }
    html[data-theme="light"] {
      --bg: #f6f8fa;
      --surface: #ffffff;
      --surface-2: #f0f3f7;
      --border: #d5dce6;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --accent-soft: rgba(37, 99, 235, 0.12);
      --warn: #d97706;
      --warn-soft: rgba(217, 119, 6, 0.12);
      --ok: #16a34a;
      --err: #dc2626;
      --purple: #7c3aed;
      --teal: #0d9488;
      --stage-bg: #e2e8f0;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 13px;
      line-height: 1.4;
    }
    /* Sticky compact top bar (38px) so embedded Vii pane keeps max room for the screenshot */
    header {
      position: sticky;
      top: 0;
      z-index: 20;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      height: 38px;
      padding: 0 10px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
    }
    .hdr-left, .hdr-right {
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
    }
    .hdr-title {
      font-weight: 700;
      font-size: 12.5px;
      white-space: nowrap;
      letter-spacing: 0.01em;
    }
    .branch-picker {
      position: relative;
      min-width: 0;
      flex: 0 1 auto;
    }
    #branch-select {
      display: inline-flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      max-width: 240px;
      min-width: 110px;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 11.5px;
      font-family: inherit;
      cursor: pointer;
      text-align: left;
    }
    #branch-select:hover,
    #branch-select[aria-expanded="true"] {
      border-color: var(--accent);
    }
    .branch-label {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      min-width: 0;
    }
    .branch-caret {
      flex: none;
      font-size: 10px;
      color: var(--muted);
    }
    /* Pure in-DOM popover so Qt WebEngine never spawns an OS-level select popup outside the webview */
    #branch-menu {
      display: none;
      position: fixed;
      z-index: 35;
      width: min(440px, calc(100vw - 16px));
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
      flex-direction: column;
      overflow: hidden;
    }
    #branch-menu.open {
      display: flex;
    }
    .branch-search-wrap {
      padding: 6px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      flex: none;
    }
    #branch-search {
      width: 100%;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 4px 7px;
      font-size: 11.5px;
      font-family: inherit;
      outline: none;
    }
    #branch-search:focus {
      border-color: var(--accent);
    }
    #branch-options {
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding: 4px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .branch-option {
      display: block;
      width: 100%;
      border: none;
      background: transparent;
      color: var(--text);
      border-radius: 5px;
      padding: 5px 8px;
      font-size: 11.5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      text-align: left;
      cursor: pointer;
      overflow-wrap: anywhere;
    }
    .branch-option.live-opt {
      font-family: system-ui, -apple-system, sans-serif;
      font-weight: 600;
    }
    .branch-option:hover,
    .branch-option.highlighted {
      background: var(--surface-2);
    }
    .branch-option.selected {
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
    }
    .branch-empty {
      padding: 8px 10px;
      color: var(--muted);
      font-size: 11.5px;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 11.5px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn:hover { border-color: var(--accent); }
    .btn.active { background: var(--accent-soft); border-color: var(--accent); color: var(--accent); }
    .badge {
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      background: var(--surface-2);
      border: 1px solid var(--border);
      white-space: nowrap;
    }
    .badge.paused { background: #b91c1c; border-color: #b91c1c; color: #fff; }
    .badge.running { background: #1d4ed8; border-color: #1d4ed8; color: #fff; }
    .badge.done { background: #15803d; border-color: #15803d; color: #fff; }

    /* Human alert / pending supervision banner */
    #alert-banner {
      display: none;
      padding: 8px 12px;
      background: #991b1b;
      color: #fff;
      font-weight: 600;
      font-size: 12px;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    #alert-banner button {
      background: #fff;
      color: #991b1b;
      border: none;
      border-radius: 5px;
      padding: 4px 10px;
      font-weight: 700;
      font-size: 11.5px;
      cursor: pointer;
      white-space: nowrap;
    }

    /* Above-the-fold hero: screenshot + glued timeline scrubber fit cleanly in ~500px pane */
    .hero {
      display: flex;
      flex-direction: column;
      background: var(--stage-bg);
      border-bottom: 1px solid var(--border);
    }
    .stage-wrap {
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      width: 100%;
      height: calc(100vh - 96px);
      min-height: 220px;
      max-height: 540px;
      overflow: hidden;
      background: var(--stage-bg);
    }
    #vision-img {
      display: block;
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      user-select: none;
    }
    #vision-empty {
      color: var(--muted);
      font-size: 12.5px;
      padding: 20px;
      text-align: center;
    }
    #viz-svg {
      position: absolute;
      pointer-events: none;
      overflow: visible;
    }
    .stage-hud {
      position: absolute;
      top: 8px;
      left: 8px;
      display: flex;
      flex-wrap: wrap;
      gap: 5px;
      align-items: center;
      pointer-events: none;
      max-width: calc(100% - 16px);
    }
    .hud-pill {
      padding: 2px 8px;
      border-radius: 5px;
      font-size: 11px;
      font-weight: 600;
      background: rgba(15, 19, 26, 0.82);
      color: #f1f5f9;
      border: 1px solid rgba(255, 255, 255, 0.14);
      backdrop-filter: blur(4px);
    }
    .hud-pill.warn { background: rgba(180, 83, 9, 0.9); border-color: rgba(251, 191, 36, 0.5); }
    .hud-pill.ok { background: rgba(21, 128, 61, 0.9); border-color: rgba(74, 222, 128, 0.45); }
    .hud-pill.err { background: rgba(185, 28, 28, 0.92); border-color: rgba(248, 113, 113, 0.5); }
    .hud-pill.info { background: rgba(29, 78, 216, 0.88); border-color: rgba(147, 197, 253, 0.45); }

    /* Glued Timeline Scrubber (54px) */
    .scrubber {
      display: flex;
      flex-direction: column;
      gap: 4px;
      padding: 6px 10px 7px 10px;
      background: var(--surface);
      border-top: 1px solid var(--border);
    }
    .scrub-row {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .scrub-nav {
      display: inline-flex;
      gap: 3px;
    }
    .scrub-nav button {
      width: 24px;
      height: 24px;
      padding: 0;
      justify-content: center;
    }
    .slider-wrap {
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 3px;
      min-width: 0;
    }
    #timeline-slider {
      width: 100%;
      margin: 0;
      accent-color: var(--accent);
      cursor: pointer;
      height: 14px;
    }
    .tick-bar {
      position: relative;
      height: 7px;
      width: 100%;
      background: var(--surface-2);
      border-radius: 4px;
      overflow: hidden;
    }
    .tick-dot {
      position: absolute;
      top: 0;
      height: 100%;
      min-width: 3px;
      border-radius: 2px;
      cursor: pointer;
      opacity: 0.78;
    }
    .tick-dot:hover, .tick-dot.active { opacity: 1; outline: 1px solid #fff; z-index: 2; }
    .scrub-counter {
      font-size: 11.5px;
      font-variant-numeric: tabular-nums;
      color: var(--muted);
      white-space: nowrap;
      min-width: 72px;
      text-align: right;
    }

    /* Below-the-fold scrollable details */
    .below {
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      padding: 10px;
    }
    @media (min-width: 960px) {
      .below { grid-template-columns: 1.15fr 1fr; }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      min-width: 0;
    }
    .card-hdr {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
    }
    .card-hdr h3 {
      margin: 0;
      font-size: 11.5px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .kv-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
    }
    .code-box {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 9px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px;
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 220px;
      overflow: auto;
    }
    .step-actions {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .btn.pass { border-color: #16a34a; color: #4ade80; }
    .btn.err { border-color: #dc2626; color: #f87171; }
    html[data-theme="light"] .btn.pass { color: #15803d; }
    html[data-theme="light"] .btn.err { color: #b91c1c; }

    /* Filterable event list */
    .filters {
      display: flex;
      gap: 4px;
      flex-wrap: wrap;
    }
    .filter-pill {
      font-size: 10.5px;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--muted);
      cursor: pointer;
    }
    .filter-pill.active {
      border-color: var(--accent);
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 600;
    }
    #steps-list {
      display: flex;
      flex-direction: column;
      gap: 5px;
      max-height: 360px;
      overflow-y: auto;
    }
    .step-row {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 6px 8px;
      background: var(--surface-2);
      border: 1px solid transparent;
      border-left: 3px solid var(--accent);
      border-radius: 5px;
      cursor: pointer;
      font-size: 12px;
    }
    .step-row:hover { border-color: var(--border); }
    .step-row.selected { border-color: var(--accent); background: var(--accent-soft); }
    .step-row .seq { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); min-width: 28px; }
    .step-row .name { font-weight: 600; white-space: nowrap; }
    .step-row .sum { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; }

    /* Slide-over Extracted Posts Drawer (collapsible overlay — never crowds screenshot) */
    #drawer-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.48);
      z-index: 40;
    }
    #drawer-backdrop.open { display: block; }
    #posts-drawer {
      position: fixed;
      top: 0;
      right: 0;
      bottom: 0;
      width: min(420px, 92vw);
      background: var(--surface);
      border-left: 1px solid var(--border);
      z-index: 50;
      display: flex;
      flex-direction: column;
      transform: translateX(100%);
      transition: transform 180ms ease;
      box-shadow: -8px 0 28px rgba(0, 0, 0, 0.35);
    }
    #posts-drawer.open { transform: translateX(0); }
    .drawer-hdr {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
    }
    .drawer-body {
      flex: 1;
      overflow-y: auto;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .post-card {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 10px;
      background: var(--surface-2);
    }
    .post-card.ad {
      border-color: rgba(245, 158, 11, 0.45);
      background: var(--warn-soft);
    }
    .post-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .pill-mini {
      padding: 1px 6px;
      border-radius: 999px;
      font-size: 10px;
      font-weight: 700;
      border: 1px solid var(--border);
    }
    .pill-mini.ad { background: rgba(245, 158, 11, 0.2); border-color: rgba(245, 158, 11, 0.5); color: var(--warn); }
    .pill-mini.votes { background: var(--accent-soft); border-color: rgba(79, 142, 247, 0.35); color: var(--accent); }
    .post-title { font-weight: 700; font-size: 12.5px; margin-bottom: 4px; }
    .post-body { font-size: 12px; color: var(--muted); white-space: pre-wrap; max-height: 110px; overflow: auto; }
    .post-card img { max-width: 100%; max-height: 150px; border-radius: 5px; margin-top: 6px; display: block; }
    .post-foot { display: flex; justify-content: space-between; align-items: center; margin-top: 6px; gap: 6px; }
    .post-link { font-size: 11px; color: var(--accent); text-decoration: none; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

    /* Branch dropdown analysis badge */
    .branch-option {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .branch-opt-badges {
      display: inline-flex;
      gap: 4px;
      flex: none;
    }
    .b-chip {
      font-family: system-ui, -apple-system, sans-serif;
      font-size: 10px;
      font-weight: 600;
      padding: 1px 5px;
      border-radius: 4px;
      border: 1px solid var(--border);
      color: var(--muted);
      background: var(--surface);
      white-space: nowrap;
    }
    .b-chip.flag { color: var(--err); border-color: rgba(239, 68, 68, 0.35); background: rgba(239, 68, 68, 0.09); }
    .b-chip.rev { color: var(--accent); border-color: rgba(79, 142, 247, 0.35); background: var(--accent-soft); }

    /* Workspace Tabs below Hero */
    .ws-tabs {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 10px 0 10px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      flex-wrap: wrap;
    }
    .ws-tab-group {
      display: flex;
      gap: 4px;
      flex-wrap: wrap;
    }
    .ws-tab {
      border: none;
      border-bottom: 2px solid transparent;
      background: transparent;
      color: var(--muted);
      padding: 6px 11px 8px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-family: inherit;
    }
    .ws-tab:hover { color: var(--text); }
    .ws-tab.active {
      color: var(--text);
      border-bottom-color: var(--accent);
    }
    .ws-tab-badge {
      font-size: 10.5px;
      font-weight: 600;
      padding: 0 6px;
      border-radius: 999px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }
    .ws-tab-badge.flag {
      color: var(--err);
      border-color: rgba(239, 68, 68, 0.35);
      background: rgba(239, 68, 68, 0.09);
    }
    .ws-tab-badge.ok {
      color: var(--ok);
      border-color: rgba(34, 197, 94, 0.35);
      background: rgba(34, 197, 94, 0.09);
    }
    .ws-panel { display: none; padding: 10px; }
    .ws-panel.active { display: block; }

    /* Related branches strip */
    #related-branches-bar {
      display: none;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 10px;
      padding: 7px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      background: var(--surface);
      font-size: 11.5px;
      color: var(--muted);
    }
    #related-branches-bar.visible { display: flex; }

    /* Selected step anchored sub-operations */
    #detail-subops {
      margin-top: 9px;
      padding-top: 9px;
      border-top: 1px solid var(--border);
      display: none;
      flex-direction: column;
      gap: 6px;
    }
    #detail-subops.visible { display: flex; }
    .subop-title {
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }
    .subop-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 6px;
    }
    .subop-chip {
      padding: 6px 8px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface-2);
      font-size: 11.5px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .subop-chip.bad {
      border-color: rgba(239, 68, 68, 0.38);
      background: rgba(239, 68, 68, 0.09);
    }
    .subop-chip-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      font-weight: 600;
    }
    .subop-kv {
      font-family: ui-monospace, monospace;
      font-size: 10px;
      color: var(--muted);
      font-weight: 500;
    }
    .subop-detail {
      font-size: 11px;
      color: var(--muted);
      line-height: 1.4;
    }

    /* Hierarchical Operation Graph Tree */
    #steps-list {
      max-height: 480px;
    }
    .frame-group {
      border: 1px solid var(--border);
      border-radius: 7px;
      background: var(--surface-2);
      overflow: hidden;
      margin-bottom: 6px;
    }
    .frame-hdr {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 6px 9px;
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      font-size: 11.5px;
      cursor: pointer;
    }
    .frame-hdr:hover { background: var(--surface-2); }
    .frame-hdr-left {
      display: flex;
      align-items: center;
      gap: 6px;
      font-weight: 600;
      min-width: 0;
    }
    .frame-hdr-meta {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 10.5px;
      color: var(--muted);
      font-family: ui-monospace, monospace;
      flex: none;
    }
    .frame-nodes {
      padding: 5px 6px 6px 10px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .tree-children {
      margin: 3px 0 4px 16px;
      padding-left: 10px;
      border-left: 1.5px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .child-row {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 3px 7px;
      border-radius: 5px;
      font-size: 11px;
      background: var(--surface);
      border: 1px solid var(--border);
      cursor: pointer;
    }
    .child-row:hover { border-color: var(--accent); }
    .child-row.bad {
      border-color: rgba(239, 68, 68, 0.38);
      background: rgba(239, 68, 68, 0.08);
    }
    .child-row.mention {
      border-color: rgba(79, 142, 247, 0.35);
      background: var(--accent-soft);
    }
    .child-status-ok { color: var(--ok); font-weight: 600; white-space: nowrap; }
    .child-status-bad { color: var(--err); font-weight: 600; white-space: nowrap; }
    .child-detail {
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }

    /* Integrated Verification Analysis Tab (Calm Monochrome Style) */
    .an-wrap { display: flex; flex-direction: column; gap: 12px; }
    .an-kpis {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 8px;
    }
    .an-kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .an-kpi-lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }
    .an-kpi-val { font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
    .an-kpi-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
    .an-vgrid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 8px;
    }
    .an-vcard {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 9px 10px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .an-tax-row {
      display: grid;
      grid-template-columns: minmax(0, 1.3fr) 110px minmax(0, 1.3fr);
      gap: 12px;
      padding: 10px 8px;
      border-bottom: 1px solid var(--border);
      border-radius: 6px;
      align-items: start;
      cursor: pointer;
    }
    .an-tax-row:hover, .an-tax-row.active { background: var(--surface-2); }
    @media (max-width: 720px) {
      .an-tax-row { grid-template-columns: 1fr; gap: 6px; }
    }
    .an-bar-track {
      height: 5px; width: 100%; border-radius: 999px;
      background: var(--surface-2); border: 1px solid var(--border); overflow: hidden;
    }
    .an-bar-fill { height: 100%; background: #64748b; border-radius: 999px; }
    .an-post-card {
      display: grid;
      grid-template-columns: 210px minmax(0, 1fr);
      gap: 12px;
      padding: 11px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface-2);
    }
    @media (max-width: 640px) {
      .an-post-card { grid-template-columns: 1fr; }
    }
    .an-thumb {
      width: 100%;
      max-height: 240px;
      object-fit: contain;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--surface);
      display: block;
    }
    .an-verdicts {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
      margin-top: 6px;
    }
    @media (max-width: 560px) {
      .an-verdicts { grid-template-columns: 1fr; }
    }

    /* Supervisor Markdown Reviews Tab */
    .rev-wrap { display: flex; flex-direction: column; gap: 12px; }
    .rev-editor {
      display: none;
      flex-direction: column;
      gap: 8px;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
    }
    .rev-editor.open { display: flex; }
    .rev-editor-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .rev-input, .rev-select, .rev-textarea {
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 9px;
      font-size: 12.5px;
      font-family: inherit;
    }
    .rev-input:focus, .rev-textarea:focus, .rev-select:focus {
      outline: none;
      border-color: var(--accent);
    }
    .rev-textarea {
      width: 100%;
      min-height: 150px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      line-height: 1.5;
      resize: vertical;
    }
    .rev-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 13px 15px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .rev-card-hdr {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
      flex-wrap: wrap;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }
    .rev-card-title { font-size: 14px; font-weight: 700; margin: 0; }
    .rev-card-meta {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
      font-size: 11px;
      color: var(--muted);
      margin-top: 3px;
    }
    .md-body { font-size: 13px; line-height: 1.58; color: var(--text); }
    .md-body h1, .md-body h2, .md-body h3 { margin: 12px 0 6px; line-height: 1.3; }
    .md-body h1 { font-size: 16px; }
    .md-body h2 { font-size: 14.5px; }
    .md-body h3 { font-size: 13.5px; }
    .md-body p { margin: 0 0 8px; }
    .md-body ul, .md-body ol { margin: 0 0 8px; padding-left: 20px; }
    .md-body li { margin-bottom: 3px; }
    .md-body blockquote {
      margin: 6px 0 10px;
      padding: 6px 11px;
      border-left: 3px solid var(--border);
      background: var(--surface-2);
      color: var(--muted);
      border-radius: 0 6px 6px 0;
    }
    .md-body code {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      padding: 1px 5px;
      border-radius: 4px;
    }
    .md-body pre {
      margin: 6px 0 10px;
      padding: 9px 11px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow-x: auto;
    }
    .md-body pre code { border: none; padding: 0; background: transparent; }
    .md-body table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 12px; }
    .md-body th, .md-body td {
      border: 1px solid var(--border);
      padding: 5px 8px;
      text-align: left;
    }
    .md-body th { background: var(--surface-2); font-weight: 600; }
    .md-body a { color: var(--accent); text-decoration: underline; }
    .traj-ref-pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 1px 7px;
      margin: 0 1px;
      border-radius: 5px;
      border: 1px solid rgba(79, 142, 247, 0.45);
      background: var(--accent-soft);
      color: var(--accent);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
      vertical-align: baseline;
      line-height: 1.45;
    }
    .traj-ref-pill:hover {
      background: var(--accent);
      color: #fff;
    }
  </style>
</head>
<body>
  <header>
    <div class="hdr-left">
      <span class="hdr-title">Agent Vision</span>
      <div class="branch-picker" id="branch-picker">
        <button id="branch-select" type="button" aria-haspopup="listbox" aria-expanded="false" title="Select live session or archived SivKit branch">
          <span id="branch-select-label" class="branch-label">● Live Session</span>
          <span class="branch-caret" aria-hidden="true">▾</span>
        </button>
        <div id="branch-menu" role="listbox" aria-label="Select live session or archived SivKit branch">
          <div class="branch-search-wrap">
            <input id="branch-search" type="text" placeholder="Filter branches…" autocomplete="off" spellcheck="false"/>
          </div>
          <div id="branch-options"></div>
        </div>
      </div>
      <button id="btn-refresh" class="btn" title="Refresh branches">↻</button>
    </div>
    <div class="hdr-right">
      <button id="btn-overlays" class="btn active" title="Toggle SVG tool-call overlays">Overlays</button>
      <button id="btn-posts" class="btn" title="Open extracted posts drawer">Posts (<span id="post-count">0</span>)</button>
      <span id="status-badge" class="badge">idle</span>
    </div>
  </header>

  <div id="alert-banner">
    <span id="alert-text">ACTION REQUIRED</span>
    <div style="display:flex;gap:6px;">
      <button id="btn-resume" onclick="resumeRun()">Resume</button>
    </div>
  </div>

  <section class="hero">
    <div class="stage-wrap" id="stage-wrap">
      <img id="vision-img" alt="Agent Vision frame" style="display:none;"/>
      <div id="vision-empty">No frame yet — run a visual task or pick an archived branch above.</div>
      <svg id="viz-svg"></svg>
      <div class="stage-hud" id="stage-hud"></div>
    </div>

    <div class="scrubber">
      <div class="scrub-row">
        <div class="scrub-nav">
          <button id="btn-prev" class="btn" title="Previous step (←)">◀</button>
          <button id="btn-next" class="btn" title="Next step (→)">▶</button>
        </div>
        <div class="slider-wrap">
          <input id="timeline-slider" type="range" min="0" max="0" value="0" step="1"/>
          <div id="tick-bar" class="tick-bar"></div>
        </div>
        <span id="scrub-counter" class="scrub-counter">0 / 0</span>
        <button id="btn-follow" class="btn active" title="Follow latest step during live run">● Tail</button>
      </div>
    </div>
  </section>

  <nav class="ws-tabs" role="tablist" aria-label="Inspector sections">
    <div class="ws-tab-group">
      <button type="button" class="ws-tab active" data-ws-tab="graph" role="tab" aria-selected="true">
        Operation Graph &amp; Steps <span class="ws-tab-badge" id="tab-badge-steps">0</span>
      </button>
      <button type="button" class="ws-tab" data-ws-tab="analysis" role="tab" aria-selected="false">
        Verification Analysis <span class="ws-tab-badge" id="tab-badge-analysis">—</span>
      </button>
      <button type="button" class="ws-tab" data-ws-tab="reviews" role="tab" aria-selected="false">
        Supervisor Reviews <span class="ws-tab-badge" id="tab-badge-reviews">0</span>
      </button>
    </div>
    <div style="display:flex;gap:6px;padding-bottom:5px;">
      <button type="button" class="btn" id="btn-cite-current" title="Open Supervisor Reviews and cite the current step">✎ Cite Step in Review</button>
    </div>
  </nav>

  <section class="ws-panel active" id="ws-panel-graph">
    <div id="related-branches-bar"></div>
    <div class="below" style="padding:0;">
      <div class="card">
        <div class="card-hdr">
          <h3 id="detail-title">Selected Step</h3>
          <div class="step-actions" id="detail-actions"></div>
        </div>
        <div class="kv-grid">
          <div>
            <div style="font-size:11px;color:var(--muted);margin-bottom:3px;">Tool Call / Arguments</div>
            <div id="detail-args" class="code-box">—</div>
          </div>
          <div>
            <div style="font-size:11px;color:var(--muted);margin-bottom:3px;">Result / Model Output</div>
            <div id="detail-out" class="code-box">—</div>
          </div>
        </div>
        <div id="detail-subops"></div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <div style="display:flex;align-items:center;gap:6px;">
            <h3>Operation Graph</h3>
            <button type="button" class="filter-pill active" id="btn-view-tree" title="Hierarchical frame -> step -> verifier tree">Tree</button>
            <button type="button" class="filter-pill" id="btn-view-flat" title="Flat chronological step list">Flat</button>
          </div>
          <div class="filters" id="event-filters">
            <button class="filter-pill active" data-filter="all">All</button>
            <button class="filter-pill" data-filter="vlm">VLM</button>
            <button class="filter-pill" data-filter="extract">Extract</button>
            <button class="filter-pill" data-filter="planner">Planner</button>
            <button class="filter-pill" data-filter="action">Act/Scroll</button>
            <button class="filter-pill" data-filter="flagged">Flagged</button>
          </div>
        </div>
        <div id="steps-list"></div>
      </div>
    </div>
  </section>

  <section class="ws-panel" id="ws-panel-analysis">
    <div id="analysis-root" class="an-wrap">
      <div class="card" style="color:var(--muted);text-align:center;padding:24px;">
        Select an archived branch to inspect atomic verification analysis.
      </div>
    </div>
  </section>

  <section class="ws-panel" id="ws-panel-reviews">
    <div class="rev-wrap">
      <div class="card-hdr" style="margin-bottom:0;">
        <div>
          <h3 style="margin:0;font-size:12px;text-transform:uppercase;letter-spacing:0.05em;color:var(--muted);">Supervisor &amp; Manager Markdown Reviews</h3>
          <div style="font-size:11.5px;color:var(--muted);margin-top:2px;">
            Free-form Markdown notes attached to this trajectory. Cite steps with <code>[[seq:54]]</code>, <code>[[post:54]]</code>, <code>[[branch:...]]</code>, or <code>vii-traj://...#seq=54</code> — every citation becomes a live jump button.
          </div>
        </div>
        <button type="button" class="btn active" id="btn-new-review">+ Write Review</button>
      </div>

      <div class="rev-editor" id="rev-editor">
        <div class="rev-editor-row">
          <input type="text" id="rev-title" class="rev-input" placeholder="Review title (e.g. Post-run audit &amp; adaptation plan)" style="flex:2;min-width:200px;"/>
          <div class="filters" id="rev-author-group" role="radiogroup" aria-label="Review author" style="align-items:center;">
            <button type="button" class="filter-pill active" data-author="human">human</button>
            <button type="button" class="filter-pill" data-author="supervisor">supervisor</button>
            <button type="button" class="filter-pill" data-author="manager">manager</button>
          </div>
          <input type="hidden" id="rev-author" value="human"/>
          <input type="text" id="rev-tags" class="rev-input" placeholder="tags (comma-separated)" style="flex:1;min-width:140px;"/>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button type="button" class="btn" id="btn-insert-seq">Insert current step [[seq]]</button>
            <button type="button" class="btn" id="btn-toggle-preview">Preview Markdown</button>
          </div>
          <span style="font-size:11px;color:var(--muted);" id="rev-editing-hint">New review</span>
        </div>
        <textarea id="rev-body" class="rev-textarea" placeholder="Write free-form Markdown analysis here...&#10;&#10;Example:&#10;- [[seq:54|Adobe ad]] missed `is_ad=true` because header was clipped.&#10;- [[seq:96]] body was complete; fixed verifier truncation bug."></textarea>
        <div id="rev-preview" class="md-body" style="display:none;padding:10px;border:1px solid var(--border);border-radius:6px;background:var(--surface-2);"></div>
        <div style="display:flex;justify-content:flex-end;gap:6px;">
          <button type="button" class="btn" id="btn-cancel-review">Cancel</button>
          <button type="button" class="btn active" id="btn-save-review">Save Review</button>
        </div>
      </div>

      <div id="reviews-list" class="rev-wrap"></div>
    </div>
  </section>

  <div id="drawer-backdrop"></div>
  <aside id="posts-drawer" aria-label="Extracted Posts">
    <div class="drawer-hdr">
      <strong style="font-size:13px;">Extracted Posts (<span id="drawer-post-count">0</span>)</strong>
      <button id="btn-close-drawer" class="btn">✕</button>
    </div>
    <div id="posts-list" class="drawer-body"></div>
  </aside>

<script>
const API_TOKEN = "__VII_API_TOKEN__";
const CAT_COLORS = {
  vlm: "#3b82f6",
  extract: "#a855f7",
  planner: "#f59e0b",
  action: "#14b8a6",
  alert: "#ef4444",
  other: "#64748b"
};

window.__viiSetTheme = function(mode) {
  document.documentElement.setAttribute("data-theme", mode === "light" ? "light" : "dark");
};

let selectedBranch = "";
let availableBranches = [];
let branchMenuOpen = false;
let branchHighlightIdx = 0;
let autoSelectedArchiveOnce = false;
let timeline = [];
let posts = [];
let operationGraph = null;
let verificationData = null;
let markdownReviews = [];
let relatedBranches = [];
let selectedIdx = 0;
let followLive = true;
let showOverlays = true;
let activeFilter = "all";
let activeWsTab = "graph";
let graphViewMode = "tree";
let analysisFilter = "vlm_flagged";
let analysisTag = "";
let editingReviewId = null;
let lastLiveUpdated = 0;
let liveBranchName = "";
let currentImageSrc = "";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function stepColor(step) {
  if (step && step.is_error) return CAT_COLORS.alert;
  const cat = (step && step.tool_viz && step.tool_viz.category) || "other";
  return CAT_COLORS[cat] || CAT_COLORS.other;
}

function setDrawerOpen(open) {
  document.getElementById("posts-drawer").classList.toggle("open", open);
  document.getElementById("drawer-backdrop").classList.toggle("open", open);
  document.getElementById("btn-posts").classList.toggle("active", open);
}

function formatJsonMaybe(val) {
  if (val === undefined || val === null || val === "") return "—";
  if (typeof val === "object") return JSON.stringify(val, null, 2);
  const s = String(val).trim();
  if ((s.startsWith("{") && s.endsWith("}")) || (s.startsWith("[") && s.endsWith("]"))) {
    try { return JSON.stringify(JSON.parse(s), null, 2); } catch (_) {}
  }
  return s;
}

function syncSvgBoxToImage() {
  const img = document.getElementById("vision-img");
  const svg = document.getElementById("viz-svg");
  const wrap = document.getElementById("stage-wrap");
  if (!img || img.style.display === "none" || !img.naturalWidth || !img.naturalHeight) {
    svg.style.display = "none";
    return;
  }
  const wrapRect = wrap.getBoundingClientRect();
  const imgRect = img.getBoundingClientRect();
  svg.style.display = showOverlays ? "block" : "none";
  svg.style.left = (imgRect.left - wrapRect.left) + "px";
  svg.style.top = (imgRect.top - wrapRect.top) + "px";
  svg.style.width = imgRect.width + "px";
  svg.style.height = imgRect.height + "px";
  svg.setAttribute("viewBox", "0 0 1000 1000");
  svg.setAttribute("preserveAspectRatio", "none");
}

function svgEl(tag, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, String(v)));
  return node;
}

function renderOverlaysForStep(step) {
  const svg = document.getElementById("viz-svg");
  const hud = document.getElementById("stage-hud");
  svg.replaceChildren();
  hud.replaceChildren();
  if (!step) return;

  const viz = step.tool_viz || {};
  hud.appendChild(el("span", "hud-pill", `#${step.seq} · ${step.name}`));

  if (viz.gate) {
    const g = viz.gate;
    hud.appendChild(el("span", "hud-pill " + (g.actionable ? "ok" : "err"),
      `gate: ${g.state} (${g.confidence})`));
  }
  if (viz.scroll) {
    const sc = viz.scroll;
    const dyTxt = sc.dy_px !== null && sc.dy_px !== undefined ? `${sc.dy_px}px` :
      (sc.fraction ? `${Math.round(sc.fraction * 100)}%` : "");
    const tone = sc.status === "stalled" || sc.dy_px === 0 ? "err" : "info";
    hud.appendChild(el("span", "hud-pill " + tone, `scroll ${sc.direction} ${dyTxt} (${sc.status})`));
  }
  if (viz.key) {
    hud.appendChild(el("span", "hud-pill warn", `key: ${viz.key}`));
  }
  (viz.badges || []).forEach(b => {
    hud.appendChild(el("span", "hud-pill " + (b.tone || ""), b.text));
  });

  if (!showOverlays) {
    svg.style.display = "none";
    return;
  }
  syncSvgBoxToImage();

  // Bounding boxes
  (viz.boxes || []).forEach(box => {
    const [x1, y1, x2, y2] = box.bbox;
    const color = box.color || "#3b82f6";
    svg.appendChild(svgEl("rect", {
      x: x1, y: y1, width: Math.max(2, x2 - x1), height: Math.max(2, y2 - y1),
      fill: color, "fill-opacity": 0.11,
      stroke: color, "stroke-width": 4,
      "stroke-dasharray": box.dashed ? "12 8" : "none",
      "vector-effect": "non-scaling-stroke"
    }));
    if (box.label) {
      const ly = Math.max(24, y1);
      const pillW = Math.min(340, Math.max(70, box.label.length * 10 + 18));
      svg.appendChild(svgEl("rect", {
        x: x1, y: ly - 24, width: pillW, height: 22, rx: 4, fill: color
      }));
      const txt = svgEl("text", {
        x: x1 + 8, y: ly - 8, fill: "#ffffff",
        "font-size": 15, "font-weight": "700", "font-family": "system-ui, sans-serif"
      });
      txt.textContent = box.label;
      svg.appendChild(txt);
    }
  });

  // Point / click / hover reticle
  if (viz.point) {
    const { x, y, label } = viz.point;
    const c = viz.kind === "hover" ? "#14b8a6" : "#f59e0b";
    svg.appendChild(svgEl("circle", {
      cx: x, cy: y, r: 22, fill: c, "fill-opacity": 0.18,
      stroke: c, "stroke-width": 4, "vector-effect": "non-scaling-stroke"
    }));
    svg.appendChild(svgEl("circle", { cx: x, cy: y, r: 5, fill: c }));
    svg.appendChild(svgEl("line", { x1: x - 34, y1: y, x2: x + 34, y2: y, stroke: c, "stroke-width": 2, "vector-effect": "non-scaling-stroke" }));
    svg.appendChild(svgEl("line", { x1: x, y1: y - 34, x2: x, y2: y + 34, stroke: c, "stroke-width": 2, "vector-effect": "non-scaling-stroke" }));
    if (label) {
      const txt = svgEl("text", {
        x: Math.min(820, x + 26), y: Math.max(26, y - 10),
        fill: "#ffffff", stroke: "#0f172a", "stroke-width": 3, "paint-order": "stroke",
        "font-size": 16, "font-weight": "700", "font-family": "system-ui, sans-serif"
      });
      txt.textContent = label;
      svg.appendChild(txt);
    }
  }

  // Scroll odometry / planned scroll vector arrow (anchor_y -> target_y when grounded)
  if (viz.scroll) {
    const sc = viz.scroll;
    const up = sc.direction === "up";
    const col = (sc.status === "stalled" || sc.dy_px === 0) ? "#ef4444" : (sc.status === "planned" ? "#f59e0b" : "#14b8a6");
    const hasAnchors = typeof sc.anchor_y === "number" && typeof sc.target_y === "number";
    const yStart = hasAnchors ? sc.anchor_y : (up ? 640 : 360);
    const yEnd = hasAnchors ? sc.target_y : (up ? 360 : 640);
    if (hasAnchors) {
      // Draw horizontal guide lines at anchor_y (source) and target_y (destination)
      svg.appendChild(svgEl("line", {
        x1: 180, y1: yStart, x2: 820, y2: yStart,
        stroke: col, "stroke-width": 3, "vector-effect": "non-scaling-stroke"
      }));
      svg.appendChild(svgEl("line", {
        x1: 180, y1: yEnd, x2: 820, y2: yEnd,
        stroke: col, "stroke-width": 3, "stroke-dasharray": "10 8", "vector-effect": "non-scaling-stroke"
      }));
      const aLbl = svgEl("text", {
        x: 186, y: Math.max(22, yStart - 8), fill: "#ffffff", stroke: "#0f172a",
        "stroke-width": 3, "paint-order": "stroke", "font-size": 15, "font-weight": "700"
      });
      aLbl.textContent = `anchor y=${yStart}`;
      svg.appendChild(aLbl);
      const tLbl = svgEl("text", {
        x: 186, y: Math.max(22, yEnd - 8), fill: "#ffffff", stroke: "#0f172a",
        "stroke-width": 3, "paint-order": "stroke", "font-size": 15, "font-weight": "700"
      });
      tLbl.textContent = `target y=${yEnd}`;
      svg.appendChild(tLbl);
    }
    svg.appendChild(svgEl("line", {
      x1: 500, y1: yStart, x2: 500, y2: yEnd,
      stroke: col, "stroke-width": 7, "stroke-linecap": "round",
      "stroke-dasharray": sc.status === "planned" ? "14 10" : "none",
      "vector-effect": "non-scaling-stroke"
    }));
    const movingUp = yEnd < yStart;
    const head = movingUp
      ? `480,${yEnd + 34} 500,${yEnd} 520,${yEnd + 34}`
      : `480,${yEnd - 34} 500,${yEnd} 520,${yEnd - 34}`;
    svg.appendChild(svgEl("polygon", { points: head, fill: col }));
  }
}

function setStageImage(src) {
  const img = document.getElementById("vision-img");
  const empty = document.getElementById("vision-empty");
  if (!src) {
    img.style.display = "none";
    empty.style.display = "block";
    document.getElementById("viz-svg").style.display = "none";
    currentImageSrc = "";
    return;
  }
  empty.style.display = "none";
  img.style.display = "block";
  if (currentImageSrc !== src) {
    currentImageSrc = src;
    img.src = src;
  } else {
    syncSvgBoxToImage();
  }
}

function renderTickBar() {
  const bar = document.getElementById("tick-bar");
  bar.replaceChildren();
  const n = timeline.length;
  if (n === 0) return;
  const wPct = Math.max(100 / n, 0.8);
  timeline.forEach((step, idx) => {
    const dot = el("div", "tick-dot" + (idx === selectedIdx ? " active" : ""));
    dot.style.left = ((idx / Math.max(1, n)) * 100) + "%";
    dot.style.width = wPct + "%";
    dot.style.background = stepColor(step);
    dot.title = `Step ${step.seq}: ${step.name}`;
    dot.addEventListener("click", () => selectStep(idx, false));
    bar.appendChild(dot);
  });
}

function setWorkspaceTab(tabName) {
  activeWsTab = tabName || "graph";
  document.querySelectorAll(".ws-tab").forEach(btn => {
    const on = btn.dataset.wsTab === activeWsTab;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".ws-panel").forEach(p => {
    p.classList.toggle("active", p.id === "ws-panel-" + activeWsTab);
  });
}

function updateWorkspaceBadges() {
  const bSteps = document.getElementById("tab-badge-steps");
  const bAn = document.getElementById("tab-badge-analysis");
  const bRev = document.getElementById("tab-badge-reviews");
  if (bSteps) bSteps.textContent = String(timeline.length);
  if (bAn) {
    if (!verificationData) {
      bAn.textContent = "none";
      bAn.className = "ws-tab-badge";
    } else {
      const fl = Number(verificationData.posts_with_vlm_mistakes || 0);
      bAn.textContent = fl > 0 ? `${fl} flagged` : "✓ clean";
      bAn.className = "ws-tab-badge " + (fl > 0 ? "flag" : "ok");
    }
  }
  if (bRev) {
    bRev.textContent = String(markdownReviews.length);
    bRev.className = "ws-tab-badge" + (markdownReviews.length > 0 ? " ok" : "");
  }
}

function findStepIndexBySeq(seq) {
  const target = Number(seq);
  return timeline.findIndex(s => Number(s.seq) === target);
}

async function jumpToTrajectoryRef(refBranch, refSeq, kind) {
  const curBranch = selectedBranch || liveBranchName;
  if (refBranch && refBranch !== curBranch) {
    selectedBranch = refBranch;
    updateBranchTriggerLabel();
    await loadArchivedBranch(refBranch);
  }
  if (refSeq !== null && refSeq !== undefined && !Number.isNaN(Number(refSeq))) {
    const idx = findStepIndexBySeq(refSeq);
    if (idx >= 0) {
      selectStep(idx, false);
      if (kind === "post" && verificationData) {
        setWorkspaceTab("analysis");
        const card = document.querySelector(`.an-post-card[data-seq="${Number(refSeq)}"]`);
        if (card) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          return;
        }
      }
      setWorkspaceTab("graph");
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }
}

function getGraphNodeBySeq(seq) {
  if (!operationGraph || !Array.isArray(operationGraph.frames)) return null;
  for (const fr of operationGraph.frames) {
    for (const nd of (fr.nodes || [])) {
      if (Number(nd.seq) === Number(seq)) return nd;
    }
  }
  return null;
}

function renderRelatedBranches() {
  const bar = document.getElementById("related-branches-bar");
  if (!bar) return;
  bar.replaceChildren();
  const rels = relatedBranches || [];
  if (!rels.length) {
    bar.classList.remove("visible");
    return;
  }
  bar.classList.add("visible");
  bar.appendChild(el("span", null, "Related trajectory branches:"));
  rels.forEach(r => {
    const btn = el("button", "btn", `${r.relation === "parent" ? "↖" : "↳"} ${r.label}: ${r.name}`);
    btn.type = "button";
    btn.addEventListener("click", () => chooseBranch(r.name));
    bar.appendChild(btn);
  });
}

function renderSelectedStepSubops(step) {
  const box = document.getElementById("detail-subops");
  if (!box) return;
  box.replaceChildren();
  if (!step) {
    box.classList.remove("visible");
    return;
  }
  const node = getGraphNodeBySeq(step.seq);
  const children = (node && node.children) || [];
  if (!children.length) {
    box.classList.remove("visible");
    return;
  }
  box.classList.add("visible");
  const verChildren = children.filter(c => c.kind === "verifier");
  const otherChildren = children.filter(c => c.kind !== "verifier");

  if (verChildren.length) {
    box.appendChild(el("div", "subop-title", `Anchored Atomic Verifiers (${verChildren.length} checks on this crop)`));
    const grid = el("div", "subop-grid");
    verChildren.forEach(v => {
      const chip = el("div", "subop-chip" + (v.ok ? "" : " bad"));
      const top = el("div", "subop-chip-top");
      top.appendChild(el("span", v.ok ? "child-status-ok" : "child-status-bad", `${v.ok ? "✓" : "✗"} ${v.short_name}`));
      if (v.kv_hit) top.appendChild(el("span", "subop-kv", "⚡ KV hit"));
      chip.appendChild(top);
      chip.appendChild(el("div", "subop-detail", v.detail || v.status_label));
      grid.appendChild(chip);
    });
    box.appendChild(grid);
  }

  if (otherChildren.length) {
    box.appendChild(el("div", "subop-title", "Linked Reviews & Citations"));
    otherChildren.forEach(ch => {
      if (ch.kind === "md_mention") {
        const row = el("div", "child-row mention");
        row.appendChild(el("span", null, `💬 ${ch.author}: ${ch.title}`));
        row.addEventListener("click", () => {
          setWorkspaceTab("reviews");
          const card = document.querySelector(`.rev-card[data-review-id="${CSS.escape(ch.review_id)}"]`);
          if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
        });
        box.appendChild(row);
      } else if (ch.kind === "step_review") {
        const row = el("div", "child-row" + (ch.verdict === "error" ? " bad" : ""));
        row.appendChild(el("span", ch.verdict === "pass" ? "child-status-ok" : "child-status-bad", `Review: ${ch.verdict}`));
        if (ch.correction) row.appendChild(el("span", "child-detail", ch.correction));
        box.appendChild(row);
      }
    });
  }
}

function renderStepsList() {
  const listEl = document.getElementById("steps-list");
  listEl.replaceChildren();
  const flaggedSeqs = new Set();
  if (verificationData && Array.isArray(verificationData.results)) {
    verificationData.results.forEach(r => {
      if ((r.mistakes || []).length) flaggedSeqs.add(Number(r.seq));
    });
  }

  const matchesFilter = (step, node) => {
    if (activeFilter === "all") return true;
    if (activeFilter === "flagged") {
      return Boolean(step.is_error || flaggedSeqs.has(Number(step.seq)) || (node && node.flagged));
    }
    const cat = (step.tool_viz && step.tool_viz.category) || "other";
    return cat === activeFilter;
  };

  // Hierarchical Operation Graph Tree mode (when graph frames exist)
  if (graphViewMode === "tree" && operationGraph && Array.isArray(operationGraph.frames) && operationGraph.frames.length) {
    let renderedCount = 0;
    operationGraph.frames.forEach(frame => {
      const visibleNodes = (frame.nodes || []).filter(nd => {
        const step = timeline[nd.step_index];
        return step && matchesFilter(step, nd);
      });
      if (!visibleNodes.length) return;
      renderedCount += visibleNodes.length;

      const grp = el("div", "frame-group");
      const hdr = el("div", "frame-hdr");
      const hLeft = el("div", "frame-hdr-left");
      hLeft.appendChild(el("span", null, `Frame #${frame.frame_index}`));
      hLeft.appendChild(el("span", "b-chip", `seq ${frame.first_seq}–${frame.last_seq}`));
      if (frame.flagged_count > 0) {
        hLeft.appendChild(el("span", "b-chip flag", `${frame.flagged_count} flagged`));
      }
      hdr.appendChild(hLeft);
      const hMeta = el("div", "frame-hdr-meta");
      hMeta.appendChild(el("span", null, `${visibleNodes.length} step${visibleNodes.length !== 1 ? "s" : ""}`));
      if (frame.verifier_count > 0) {
        hMeta.appendChild(el("span", null, `· ⚡ ${frame.verifier_count} checks`));
      }
      hdr.appendChild(hMeta);
      hdr.addEventListener("click", () => selectStep(frame.first_step_index, false));
      grp.appendChild(hdr);

      const nodesWrap = el("div", "frame-nodes");
      visibleNodes.forEach(nd => {
        const step = timeline[nd.step_index];
        const row = el("div", "step-row" + (nd.step_index === selectedIdx ? " selected" : ""));
        row.style.borderLeftColor = nd.flagged ? CAT_COLORS.alert : stepColor(step);
        row.appendChild(el("span", "seq", `#${nd.seq}`));
        row.appendChild(el("span", "name", nd.name));
        if (nd.flagged) {
          row.appendChild(el("span", "b-chip flag", (nd.mistakes || []).join(", ") || "flagged"));
        }
        row.appendChild(el("span", "sum", nd.summary || step.result_text || ""));
        row.addEventListener("click", () => selectStep(nd.step_index, false));
        nodesWrap.appendChild(row);

        const children = nd.children || [];
        if (children.length) {
          const chWrap = el("div", "tree-children");
          children.forEach(ch => {
            if (ch.kind === "verifier") {
              const crow = el("div", "child-row" + (ch.ok ? "" : " bad"));
              crow.appendChild(el("span", ch.ok ? "child-status-ok" : "child-status-bad", `${ch.ok ? "✓" : "✗"} ${ch.short_name}`));
              if (ch.kv_hit) crow.appendChild(el("span", "subop-kv", "⚡ KV"));
              crow.appendChild(el("span", "child-detail", ch.detail || ch.status_label));
              crow.addEventListener("click", e => {
                e.stopPropagation();
                selectStep(nd.step_index, false);
              });
              chWrap.appendChild(crow);
            } else if (ch.kind === "md_mention") {
              const crow = el("div", "child-row mention");
              crow.appendChild(el("span", null, `💬 ${ch.author}: ${ch.title}`));
              crow.addEventListener("click", e => {
                e.stopPropagation();
                setWorkspaceTab("reviews");
              });
              chWrap.appendChild(crow);
            } else if (ch.kind === "step_review") {
              const crow = el("div", "child-row" + (ch.verdict === "error" ? " bad" : ""));
              crow.appendChild(el("span", ch.verdict === "pass" ? "child-status-ok" : "child-status-bad", `Review: ${ch.verdict}`));
              if (ch.correction) crow.appendChild(el("span", "child-detail", ch.correction));
              crow.addEventListener("click", e => {
                e.stopPropagation();
                selectStep(nd.step_index, false);
              });
              chWrap.appendChild(crow);
            }
          });
          nodesWrap.appendChild(chWrap);
        }
      });
      grp.appendChild(nodesWrap);
      listEl.appendChild(grp);
    });
    if (!renderedCount) {
      listEl.appendChild(el("div", null, "No steps match the current filter.")).style.color = "var(--muted)";
    }
    return;
  }

  // Flat list fallback / live session mode
  timeline.forEach((step, idx) => {
    if (!matchesFilter(step, null)) return;
    const row = el("div", "step-row" + (idx === selectedIdx ? " selected" : ""));
    row.style.borderLeftColor = stepColor(step);
    row.appendChild(el("span", "seq", `#${step.seq}`));
    row.appendChild(el("span", "name", step.name));
    row.appendChild(el("span", "sum", step.result_text || step.summary || ""));
    row.addEventListener("click", () => selectStep(idx, false));
    listEl.appendChild(row);
  });
}

function renderAnalysisPanel() {
  const root = document.getElementById("analysis-root");
  if (!root) return;
  root.replaceChildren();
  const branchName = selectedBranch || liveBranchName;
  if (!verificationData) {
    const empty = el("div", "card");
    empty.style.padding = "20px";
    empty.appendChild(el("div", null, "No atomic VLM verification report saved for this branch yet."));
    if (branchName) {
      const pre = el("div", "code-box", `vii-visual verify-branch ${branchName} --unload-after`);
      pre.style.marginTop = "8px";
      empty.appendChild(pre);
    }
    root.appendChild(empty);
    return;
  }

  const d = verificationData;
  const total = Number(d.posts_verified || 0);
  const clean = Number(d.posts_clean_vlm || 0);
  const flagged = Number(d.posts_with_vlm_mistakes || 0);
  const silent = Number(d.silent_misses_caught || 0);
  const cleanPct = Math.round(Number(d.vlm_clean_rate || 0) * 1000) / 10;

  // KPI strip
  const kpis = el("div", "an-kpis");
  [
    ["Posts Verified", String(total), `${d.kv_hits || 0}/${d.kv_attempts || 0} KV hits · ${d.elapsed_s || 0}s`, ""],
    ["Passed All 4", `${cleanPct}%`, `${clean} of ${total} posts clean`, "color:var(--ok)"],
    ["Flagged by VLM", String(flagged), "posts needing review", "color:var(--err)"],
    ["Silent Misses", String(silent), "missed by legacy text audit", "color:var(--purple)"],
  ].forEach(([lbl, val, sub, st]) => {
    const box = el("div", "an-kpi");
    box.appendChild(el("div", "an-kpi-lbl", lbl));
    const v = el("div", "an-kpi-val", val);
    if (st) v.setAttribute("style", st);
    box.appendChild(v);
    box.appendChild(el("div", "an-kpi-sub", sub));
    kpis.appendChild(box);
  });
  root.appendChild(kpis);

  // Taxonomy & Adaptation Plan (calm monochrome bars)
  const taxCard = el("div", "card");
  const taxHdr = el("div", "card-hdr");
  taxHdr.appendChild(el("h3", null, "Mistake Taxonomy & Adaptation Plan (click to filter)"));
  if (analysisTag) {
    const clr = el("button", "btn active", `Pattern: ${analysisTag} ×`);
    clr.addEventListener("click", () => { analysisTag = ""; renderAnalysisPanel(); });
    taxHdr.appendChild(clr);
  }
  taxCard.appendChild(taxHdr);
  const taxonomy = d.mistake_taxonomy || [];
  const maxCnt = Math.max(1, ...taxonomy.map(t => Number(t.count || 0)));
  taxonomy.forEach(t => {
    const row = el("div", "an-tax-row" + (analysisTag === t.tag ? " active" : ""));
    const c1 = el("div");
    const h = el("div", null);
    h.style.display = "flex";
    h.style.alignItems = "center";
    h.style.gap = "6px";
    h.style.flexWrap = "wrap";
    const nm = el("strong", null, t.label || t.tag);
    h.appendChild(nm);
    h.appendChild(el("span", "b-chip" + (t.severity === "high" ? " flag" : ""), t.severity || "medium"));
    h.appendChild(el("span", "b-chip", t.source === "vlm_verifier" ? "VLM verifier" : "Text audit"));
    c1.appendChild(h);
    if (t.summary) {
      const sm = el("div", null, t.summary);
      sm.style.cssText = "font-size:11.5px;color:var(--muted);margin-top:3px;";
      c1.appendChild(sm);
    }

    const c2 = el("div");
    c2.appendChild(el("div", null, `${t.count} hit${t.count !== 1 ? "s" : ""}`)).style.fontWeight = "700";
    const track = el("div", "an-bar-track");
    const fill = el("div", "an-bar-fill");
    fill.style.width = Math.max(8, Math.round((Number(t.count || 0) / maxCnt) * 100)) + "%";
    track.appendChild(fill);
    c2.appendChild(track);

    const c3 = el("div");
    c3.appendChild(el("span", "b-chip", t.ladder_level || "L1 Context"));
    const fx = el("div", null, t.fix_approach || "");
    fx.style.cssText = "font-size:11.5px;color:var(--muted);margin-top:3px;";
    c3.appendChild(fx);

    row.appendChild(c1);
    row.appendChild(c2);
    row.appendChild(c3);
    row.addEventListener("click", () => {
      analysisTag = analysisTag === t.tag ? "" : t.tag;
      renderAnalysisPanel();
    });
    taxCard.appendChild(row);
  });
  root.appendChild(taxCard);

  // Filterable Post Cards with Jump-to-Step
  const postsCard = el("div", "card");
  const pHdr = el("div", "card-hdr");
  pHdr.appendChild(el("h3", null, "Verified Posts"));
  const fBar = el("div", "filters");
  const results = d.results || [];
  const counts = {
    vlm_flagged: results.filter(r => (r.mistakes || []).length).length,
    silent: results.filter(r => r.caught_silently).length,
    clean: results.filter(r => !(r.mistakes || []).length).length,
    all: results.length,
  };
  [
    ["vlm_flagged", `VLM-Flagged (${counts.vlm_flagged})`],
    ["silent", `Silent (${counts.silent})`],
    ["clean", `Clean (${counts.clean})`],
    ["all", `All (${counts.all})`],
  ].forEach(([key, label]) => {
    const b = el("button", "filter-pill" + (!analysisTag && analysisFilter === key ? " active" : ""), label);
    b.addEventListener("click", () => {
      analysisTag = "";
      analysisFilter = key;
      renderAnalysisPanel();
    });
    fBar.appendChild(b);
  });
  pHdr.appendChild(fBar);
  postsCard.appendChild(pHdr);

  const filtered = results.filter(r => {
    const tags = [...(r.mistakes || []), ...(r.heuristic_anomalies || [])];
    if (analysisTag) return tags.includes(analysisTag);
    if (analysisFilter === "vlm_flagged") return (r.mistakes || []).length > 0;
    if (analysisFilter === "silent") return Boolean(r.caught_silently);
    if (analysisFilter === "clean") return !(r.mistakes || []).length;
    return true;
  });

  const list = el("div", "an-wrap");
  if (!filtered.length) {
    list.appendChild(el("div", null, "No posts match this filter.")).style.color = "var(--muted)";
  }
  filtered.forEach(r => {
    const card = el("div", "an-post-card");
    card.dataset.seq = String(r.seq);
    const mediaCol = el("div");
    if (r.thumbnail_b64) {
      const im = document.createElement("img");
      im.className = "an-thumb";
      im.src = "data:image/jpeg;base64," + r.thumbnail_b64;
      im.alt = `seq ${r.seq} crop`;
      mediaCol.appendChild(im);
    }
    const jumpBtn = el("button", "btn active", `Inspect seq #${r.seq} on Stage ↗`);
    jumpBtn.style.cssText = "width:100%;justify-content:center;margin-top:6px;";
    jumpBtn.addEventListener("click", () => jumpToTrajectoryRef(branchName, r.seq, "step"));
    mediaCol.appendChild(jumpBtn);
    card.appendChild(mediaCol);

    const bodyCol = el("div");
    const top = el("div");
    top.style.cssText = "display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;";
    top.appendChild(el("span", "b-chip", `seq ${r.seq}`));
    if (r.caught_silently) top.appendChild(el("span", "b-chip rev", "Silent miss"));
    (r.mistakes || []).forEach(m => top.appendChild(el("span", "b-chip flag", m)));
    (r.heuristic_anomalies || []).forEach(h => {
      if (!(r.mistakes || []).includes(h)) top.appendChild(el("span", "b-chip", h));
    });
    const citeBtn = el("button", "btn", "✎ Cite");
    citeBtn.style.marginLeft = "auto";
    citeBtn.addEventListener("click", () => openReviewEditorWithSeq(r.seq));
    top.appendChild(citeBtn);
    bodyCol.appendChild(top);

    const ext = r.extracted || {};
    bodyCol.appendChild(el("div", "post-title", ext.title || "(empty title)"));
    const metaLine = `author=${ext.author || "(none)"} · is_ad=${Boolean(ext.is_ad)}` + (ext.vote_count ? ` · ▲ ${ext.vote_count}` : "");
    const metaEl = el("div", null, metaLine);
    metaEl.style.cssText = "font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);margin-bottom:4px;";
    bodyCol.appendChild(metaEl);
    if (ext.body_text) {
      bodyCol.appendChild(el("div", "post-body", ext.body_text));
    }

    const vgrid = el("div", "an-verdicts");
    const vers = r.verifiers || {};
    [
      ["verify_post_header", "Post Header", v => v.has_header === true, v => v.reason || (v.has_header ? "Header visible" : "Header clipped")],
      ["verify_ad_cues", "Ad Cues", v => Boolean(v.is_ad) === Boolean(ext.is_ad), v => ((v.cues || []).length ? `Cues: ${v.cues.join(", ")}. ` : "") + (v.reason || "")],
      ["verify_title_is_card_headline", "Card Headline", v => v.is_card_headline !== false, v => v.reason || ""],
      ["verify_body_not_omitted", "Body Recall", v => v.body_omitted !== true, v => v.reason || ""],
    ].forEach(([vk, label, okFn, reasonFn]) => {
      const parsed = (vers[vk] && vers[vk].parsed) || {};
      const ok = okFn(parsed);
      const chip = el("div", "subop-chip" + (ok ? "" : " bad"));
      const ct = el("div", "subop-chip-top");
      ct.appendChild(el("span", ok ? "child-status-ok" : "child-status-bad", `${ok ? "✓" : "✗"} ${label}`));
      chip.appendChild(ct);
      const rTxt = reasonFn(parsed);
      if (rTxt && rTxt.toLowerCase() !== "short cue") {
        chip.appendChild(el("div", "subop-detail", rTxt));
      }
      vgrid.appendChild(chip);
    });
    bodyCol.appendChild(vgrid);
    card.appendChild(bodyCol);
    list.appendChild(card);
  });
  postsCard.appendChild(list);
  root.appendChild(postsCard);
}

/* ── XSS-safe Markdown renderer with clickable trajectory reference pills ── */
function appendInlineMarkdown(parent, text, defaultBranch) {
  const tokenRe = /(`[^`]+`|\\*\\*[^*]+\\*\\*|\\*[^*]+\\*|\\[\\[(seq|step|post):(\\d+)(?:\\|([^\\]]+))?\\]\\]|\\[\\[branch:([^\\]|]+)(?:\\|([^\\]]+))?\\]\\]|\\[([^\\]]+)\\]\\(([^)]+)\\)|(vii-traj:\\/\\/[^\\s)<>"']+))/gi;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    const full = m[0];
    if (full.startsWith("`")) {
      parent.appendChild(el("code", null, full.slice(1, -1)));
    } else if (full.startsWith("**")) {
      parent.appendChild(el("strong", null, full.slice(2, -2)));
    } else if (full.startsWith("*")) {
      parent.appendChild(el("em", null, full.slice(1, -1)));
    } else if (m[2] && m[3]) {
      const kind = m[2].toLowerCase();
      const seq = Number(m[3]);
      const lbl = (m[4] || `${kind === "post" ? "post" : "seq"} #${seq}`).trim();
      const pill = el("button", "traj-ref-pill", `↗ ${lbl}`);
      pill.type = "button";
      pill.title = `Jump to step #${seq}`;
      pill.addEventListener("click", () => jumpToTrajectoryRef(defaultBranch, seq, kind));
      parent.appendChild(pill);
    } else if (m[5]) {
      const br = m[5].trim();
      const lbl = (m[6] || br).trim();
      const pill = el("button", "traj-ref-pill", `↗ ${lbl}`);
      pill.type = "button";
      pill.title = `Switch to branch ${br}`;
      pill.addEventListener("click", () => jumpToTrajectoryRef(br, null, "branch"));
      parent.appendChild(pill);
    } else if (m[7] && m[8]) {
      const lbl = m[7];
      const href = m[8].trim();
      if (href.startsWith("vii-traj://")) {
        const parsed = parseTrajUri(href);
        const pill = el("button", "traj-ref-pill", `↗ ${lbl}`);
        pill.type = "button";
        pill.title = href;
        pill.addEventListener("click", () => jumpToTrajectoryRef(parsed.branch, parsed.seq, "step"));
        parent.appendChild(pill);
      } else if (/^https?:\\/\\//i.test(href)) {
        const a = el("a", null, lbl);
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        parent.appendChild(a);
      } else {
        parent.appendChild(document.createTextNode(full));
      }
    } else if (m[9]) {
      const parsed = parseTrajUri(m[9]);
      const lbl = parsed.seq !== null ? `seq #${parsed.seq}` : parsed.branch;
      const pill = el("button", "traj-ref-pill", `↗ ${lbl}`);
      pill.type = "button";
      pill.title = m[9];
      pill.addEventListener("click", () => jumpToTrajectoryRef(parsed.branch, parsed.seq, "step"));
      parent.appendChild(pill);
    }
    last = tokenRe.lastIndex;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}

function parseTrajUri(uri) {
  const clean = uri.replace(/^vii-traj:\\/\\//i, "");
  const [br, frag] = clean.split("#");
  let seq = null;
  if (frag) {
    frag.split("&").forEach(kv => {
      const [k, v] = kv.split("=");
      if (k === "seq" && /^\\d+$/.test(v || "")) seq = Number(v);
    });
  }
  return { branch: br || "", seq };
}

function renderMarkdownInto(container, mdText, defaultBranch) {
  container.replaceChildren();
  const lines = String(mdText || "").replace(/\\r\\n/g, "\\n").split("\\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    // Fenced code block
    if (line.trim().startsWith("```")) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      const pre = el("pre");
      pre.appendChild(el("code", null, codeLines.join("\\n")));
      container.appendChild(pre);
      continue;
    }
    // Headings
    const hm = /^(#{1,3})\\s+(.*)$/.exec(line);
    if (hm) {
      const h = el("h" + hm[1].length);
      appendInlineMarkdown(h, hm[2], defaultBranch);
      container.appendChild(h);
      i++;
      continue;
    }
    // Blockquote
    if (line.trim().startsWith(">")) {
      const bq = el("blockquote");
      const qLines = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        qLines.push(lines[i].replace(/^\\s*>\\s?/, ""));
        i++;
      }
      appendInlineMarkdown(bq, qLines.join(" "), defaultBranch);
      container.appendChild(bq);
      continue;
    }
    // Markdown table
    if (line.includes("|") && i + 1 < lines.length && /^\\s*\\|?[\\s:-]+\\|/.test(lines[i + 1])) {
      const tbl = el("table");
      const splitCells = row => row.trim().replace(/^\\||\\|$/g, "").split("|").map(c => c.trim());
      const thead = el("thead");
      const htr = el("tr");
      splitCells(line).forEach(c => {
        const th = el("th");
        appendInlineMarkdown(th, c, defaultBranch);
        htr.appendChild(th);
      });
      thead.appendChild(htr);
      tbl.appendChild(thead);
      i += 2;
      const tbody = el("tbody");
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const tr = el("tr");
        splitCells(lines[i]).forEach(c => {
          const td = el("td");
          appendInlineMarkdown(td, c, defaultBranch);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
        i++;
      }
      tbl.appendChild(tbody);
      container.appendChild(tbl);
      continue;
    }
    // Bullet or numbered list
    if (/^\\s*[-*]\\s+/.test(line) || /^\\s*\\d+\\.\\s+/.test(line)) {
      const ordered = /^\\s*\\d+\\.\\s+/.test(line);
      const list = el(ordered ? "ol" : "ul");
      while (i < lines.length && (ordered ? /^\\s*\\d+\\.\\s+/.test(lines[i]) : /^\\s*[-*]\\s+/.test(lines[i]))) {
        const li = el("li");
        const content = lines[i].replace(ordered ? /^\\s*\\d+\\.\\s+/ : /^\\s*[-*]\\s+/, "");
        appendInlineMarkdown(li, content, defaultBranch);
        list.appendChild(li);
        i++;
      }
      container.appendChild(list);
      continue;
    }
    // Paragraph
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("```") &&
      !/^(#{1,3})\\s+/.test(lines[i]) &&
      !lines[i].trim().startsWith(">") &&
      !/^\\s*[-*]\\s+/.test(lines[i]) &&
      !/^\\s*\\d+\\.\\s+/.test(lines[i])
    ) {
      pLines.push(lines[i]);
      i++;
    }
    const p = el("p");
    appendInlineMarkdown(p, pLines.join(" "), defaultBranch);
    container.appendChild(p);
  }
}

function renderReviewsPanel() {
  const list = document.getElementById("reviews-list");
  if (!list) return;
  list.replaceChildren();
  const branchName = selectedBranch || liveBranchName;
  if (!markdownReviews.length) {
    const empty = el("div", "card", "No supervisor Markdown reviews on this branch yet. Click '+ Write Review' or run `vii-visual add-review <branch> --title ... --body ...`.");
    empty.style.cssText = "color:var(--muted);padding:18px;text-align:center;";
    list.appendChild(empty);
    return;
  }
  markdownReviews.forEach(rev => {
    const card = el("article", "rev-card");
    card.dataset.reviewId = rev.id;
    const hdr = el("div", "rev-card-hdr");
    const left = el("div");
    left.appendChild(el("h4", "rev-card-title", rev.title || "Supervisor Review"));
    const meta = el("div", "rev-card-meta");
    meta.appendChild(el("span", "b-chip rev", rev.author || "supervisor"));
    if (rev.updated_at) meta.appendChild(el("span", null, rev.updated_at.replace("T", " ").slice(0, 19) + " UTC"));
    (rev.tags || []).forEach(t => meta.appendChild(el("span", "b-chip", t)));
    if ((rev.refs || []).length) {
      meta.appendChild(el("span", null, `· ${rev.refs.length} trajectory ref${rev.refs.length !== 1 ? "s" : ""}`));
    }
    left.appendChild(meta);
    hdr.appendChild(left);

    const actions = el("div");
    actions.style.cssText = "display:flex;gap:5px;";
    const bEdit = el("button", "btn", "Edit");
    bEdit.addEventListener("click", () => openReviewEditor(rev));
    const bDel = el("button", "btn err", "Delete");
    bDel.addEventListener("click", () => deleteMarkdownReview(rev.id));
    actions.appendChild(bEdit);
    actions.appendChild(bDel);
    hdr.appendChild(actions);
    card.appendChild(hdr);

    const body = el("div", "md-body");
    renderMarkdownInto(body, rev.body || "", branchName);
    card.appendChild(body);
    list.appendChild(card);
  });
}

function setReviewAuthor(val) {
  const authorVal = val || "human";
  const hidden = document.getElementById("rev-author");
  if (hidden) hidden.value = authorVal;
  document.querySelectorAll("#rev-author-group [data-author]").forEach(b => {
    b.classList.toggle("active", b.dataset.author === authorVal);
  });
}

function openReviewEditor(existing) {
  const ed = document.getElementById("rev-editor");
  const titleEl = document.getElementById("rev-title");
  const tagsEl = document.getElementById("rev-tags");
  const bodyEl = document.getElementById("rev-body");
  const hintEl = document.getElementById("rev-editing-hint");
  const prevEl = document.getElementById("rev-preview");
  if (!ed) return;
  editingReviewId = existing ? existing.id : null;
  titleEl.value = existing ? (existing.title || "") : "";
  setReviewAuthor(existing ? (existing.author || "human") : "human");
  tagsEl.value = existing ? (existing.tags || []).join(", ") : "";
  bodyEl.value = existing ? (existing.body || "") : "";
  hintEl.textContent = existing ? `Editing ${existing.id}` : "New review";
  prevEl.style.display = "none";
  ed.classList.add("open");
  titleEl.focus();
}

function openReviewEditorWithSeq(seq) {
  setWorkspaceTab("reviews");
  const ed = document.getElementById("rev-editor");
  const bodyEl = document.getElementById("rev-body");
  if (!ed.classList.contains("open")) openReviewEditor(null);
  const citation = `[[seq:${seq}]]`;
  const cur = bodyEl.value;
  bodyEl.value = cur + (cur && !cur.endsWith(" ") && !cur.endsWith("\\n") ? " " : "") + citation + " ";
  bodyEl.focus();
}

async function saveMarkdownReview() {
  const branch = selectedBranch || liveBranchName;
  if (!branch) { alert("Select a branch first."); return; }
  const title = document.getElementById("rev-title").value.trim() || "Supervisor Review";
  const author = document.getElementById("rev-author").value || "human";
  const tags = document.getElementById("rev-tags").value.split(",").map(s => s.trim()).filter(Boolean);
  const body = document.getElementById("rev-body").value;
  if (!body.trim()) { alert("Review body cannot be empty."); return; }
  const res = await fetch("./api/branch/reviews", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Vii-Token": API_TOKEN },
    body: JSON.stringify({ branch, title, author, tags, body, review_id: editingReviewId })
  });
  if (!res.ok) { alert("Failed to save review."); return; }
  document.getElementById("rev-editor").classList.remove("open");
  editingReviewId = null;
  if (selectedBranch) await loadArchivedBranch(selectedBranch);
  refreshBranches();
}

async function deleteMarkdownReview(reviewId) {
  const branch = selectedBranch || liveBranchName;
  if (!branch || !confirm("Delete this review?")) return;
  const res = await fetch(`./api/branch/reviews/${encodeURIComponent(reviewId)}?branch=${encodeURIComponent(branch)}`, {
    method: "DELETE",
    headers: { "X-Vii-Token": API_TOKEN }
  });
  if (res.ok && selectedBranch) {
    await loadArchivedBranch(selectedBranch);
    refreshBranches();
  }
}

function renderSelectedStep() {
  const slider = document.getElementById("timeline-slider");
  const counter = document.getElementById("scrub-counter");
  const n = timeline.length;
  slider.max = String(Math.max(0, n - 1));
  if (n === 0) {
    slider.value = "0";
    counter.textContent = "0 / 0";
    document.getElementById("detail-title").textContent = "Selected Step";
    document.getElementById("detail-args").textContent = "—";
    document.getElementById("detail-out").textContent = "—";
    document.getElementById("detail-actions").replaceChildren();
    renderOverlaysForStep(null);
    return;
  }
  selectedIdx = Math.max(0, Math.min(n - 1, selectedIdx));
  slider.value = String(selectedIdx);
  counter.textContent = `${selectedIdx + 1} / ${n}`;

  const step = timeline[selectedIdx];
  let imgSrc = "";
  if (step.image_blob) {
    imgSrc = "./api/blob/" + encodeURI(step.image_blob);
  } else if (step.frame_id) {
    imgSrc = "./api/frame/" + encodeURIComponent(step.frame_id) + ".png";
  } else if (!selectedBranch && lastLiveUpdated) {
    imgSrc = "./api/frame.png?t=" + lastLiveUpdated;
  }
  setStageImage(imgSrc);
  renderOverlaysForStep(step);

  document.getElementById("detail-title").textContent = `Step #${step.seq} · ${step.name}`;
  document.getElementById("detail-args").textContent = formatJsonMaybe(step.arguments);
  const outParts = [];
  if (step.result_text || step.summary) outParts.push(step.result_text || step.summary);
  if (step.assistant_text) outParts.push(formatJsonMaybe(step.assistant_text));
  document.getElementById("detail-out").textContent = outParts.join("\\n\\n") || "—";

  const actEl = document.getElementById("detail-actions");
  actEl.replaceChildren();
  const branchForReview = selectedBranch || liveBranchName;
  const targetId = step.assistant_message_id || step.target_id;
  if (branchForReview && targetId) {
    const bPass = el("button", "btn pass", "✓ Pass");
    bPass.addEventListener("click", () => submitReview(branchForReview, targetId, "pass"));
    const bErr = el("button", "btn err", "✕ Error + Hint");
    bErr.addEventListener("click", () => submitReview(branchForReview, targetId, "error"));
    actEl.appendChild(bPass);
    actEl.appendChild(bErr);
  }

  renderSelectedStepSubops(step);
  renderTickBar();
  renderStepsList();
}

function selectStep(idx, keepFollow) {
  if (!keepFollow) {
    followLive = false;
    document.getElementById("btn-follow").classList.remove("active");
  }
  selectedIdx = Math.max(0, Math.min(Math.max(0, timeline.length - 1), idx));
  renderSelectedStep();
}

function renderPostsDrawer() {
  document.getElementById("post-count").textContent = String(posts.length);
  document.getElementById("drawer-post-count").textContent = String(posts.length);
  const list = document.getElementById("posts-list");
  list.replaceChildren();
  if (!posts.length) {
    list.appendChild(el("div", null, "No extracted posts yet.")).style.color = "var(--muted)";
    return;
  }
  posts.forEach((p, idx) => {
    const card = el("div", "post-card" + (p.is_ad ? " ad" : ""));
    const meta = el("div", "post-meta");
    meta.appendChild(el("span", null, `#${idx + 1}`));
    if (p.is_ad) meta.appendChild(el("span", "pill-mini ad", "Promoted"));
    if (p.vote_count) meta.appendChild(el("span", "pill-mini votes", `▲ ${p.vote_count}`));
    if (p.author) meta.appendChild(el("span", null, p.author));
    if (p.timestamp_text) meta.appendChild(el("span", null, `· ${p.timestamp_text}`));
    card.appendChild(meta);

    if (p.title) card.appendChild(el("div", "post-title", p.title));
    if (p.body_text) card.appendChild(el("div", "post-body", p.body_text));

    (p.media_crops || []).forEach(c => {
      if (c && typeof c.blob_path === "string" && c.blob_path.length > 0 && !c.blob_path.includes("..")) {
        const im = document.createElement("img");
        im.src = "./api/blob/" + encodeURI(c.blob_path);
        card.appendChild(im);
      }
    });

    const foot = el("div", "post-foot");
    if (p.post_url) {
      const a = el("a", "post-link", p.post_id ? `reddit:${p.post_id}` : p.post_url);
      a.href = p.post_url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      foot.appendChild(a);
    } else {
      foot.appendChild(el("span", null, ""));
    }
    if (typeof p.step_index === "number" && p.step_index >= 0) {
      const jump = el("button", "btn", "Jump to Step");
      jump.addEventListener("click", () => {
        setDrawerOpen(false);
        selectStep(p.step_index, false);
      });
      foot.appendChild(jump);
    }
    card.appendChild(foot);
    list.appendChild(card);
  });
}

function updateBranchTriggerLabel() {
  const lbl = document.getElementById("branch-select-label");
  const trigger = document.getElementById("branch-select");
  if (lbl) lbl.textContent = selectedBranch || "● Live Session";
  if (trigger) {
    trigger.title = selectedBranch
      ? selectedBranch
      : "Select live session or archived SivKit branch";
  }
}

function getFilteredBranchItems() {
  const searchEl = document.getElementById("branch-search");
  const query = (searchEl ? searchEl.value : "").trim().toLowerCase();
  const items = [{ value: "", label: "● Live Session", isLive: true, analysis: null }];
  availableBranches.forEach(b => {
    items.push({ value: b.name, label: b.name, isLive: false, analysis: b.analysis || null });
  });
  if (!query) return items;
  return items.filter(it => it.label.toLowerCase().includes(query));
}

function positionBranchMenu() {
  const trigger = document.getElementById("branch-select");
  const menu = document.getElementById("branch-menu");
  if (!trigger || !menu) return;
  const rect = trigger.getBoundingClientRect();
  const pad = 8;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const menuWidth = Math.min(440, Math.max(180, vw - pad * 2));
  const left = Math.max(pad, Math.min(Math.round(rect.left), vw - menuWidth - pad));
  const top = Math.max(pad, Math.min(Math.round(rect.bottom + 4), Math.max(pad, vh - 120)));
  const maxHeight = Math.max(100, vh - top - pad);
  menu.style.left = left + "px";
  menu.style.top = top + "px";
  menu.style.width = menuWidth + "px";
  menu.style.maxHeight = maxHeight + "px";
}

function renderBranchMenu() {
  const list = document.getElementById("branch-options");
  if (!list) return;
  const items = getFilteredBranchItems();
  list.replaceChildren();
  if (!items.length) {
    list.appendChild(el("div", "branch-empty", "No matching branches."));
    branchHighlightIdx = -1;
    return;
  }
  branchHighlightIdx = Math.max(0, Math.min(items.length - 1, branchHighlightIdx));
  items.forEach((item, idx) => {
    const isSel = item.value === selectedBranch;
    const isHi = idx === branchHighlightIdx;
    const cls = "branch-option"
      + (item.isLive ? " live-opt" : "")
      + (isSel ? " selected" : "")
      + (isHi ? " highlighted" : "");
    const btn = el("button", cls);
    btn.type = "button";
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
    btn.title = item.label;
    btn.appendChild(el("span", null, item.label));
    if (item.analysis) {
      const badges = el("span", "branch-opt-badges");
      if (item.analysis.has_verification) {
        const fl = Number(item.analysis.flagged_count || 0);
        badges.appendChild(el("span", "b-chip" + (fl > 0 ? " flag" : ""), fl > 0 ? `${fl} flagged` : "verified"));
      }
      if (item.analysis.review_count > 0) {
        badges.appendChild(el("span", "b-chip rev", `${item.analysis.review_count} rev`));
      }
      btn.appendChild(badges);
    }
    btn.addEventListener("mouseenter", () => {
      branchHighlightIdx = idx;
      list.querySelectorAll(".branch-option").forEach((n, i) => n.classList.toggle("highlighted", i === idx));
    });
    btn.addEventListener("click", () => chooseBranch(item.value));
    list.appendChild(btn);
  });
}

function setBranchMenuOpen(open) {
  const menu = document.getElementById("branch-menu");
  const trigger = document.getElementById("branch-select");
  const searchEl = document.getElementById("branch-search");
  if (!menu || !trigger) return;
  branchMenuOpen = Boolean(open);
  menu.classList.toggle("open", branchMenuOpen);
  trigger.setAttribute("aria-expanded", branchMenuOpen ? "true" : "false");
  if (branchMenuOpen) {
    if (searchEl) searchEl.value = "";
    const items = getFilteredBranchItems();
    const selIdx = items.findIndex(it => it.value === selectedBranch);
    branchHighlightIdx = selIdx >= 0 ? selIdx : 0;
    renderBranchMenu();
    positionBranchMenu();
    const activeEl = menu.querySelector(".branch-option.selected") || menu.querySelector(".branch-option.highlighted");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
    if (searchEl) searchEl.focus();
  }
}

function chooseBranch(branchValue) {
  selectedBranch = branchValue || "";
  updateBranchTriggerLabel();
  setBranchMenuOpen(false);
  if (selectedBranch) {
    loadArchivedBranch(selectedBranch);
  } else {
    operationGraph = null;
    verificationData = null;
    markdownReviews = [];
    relatedBranches = [];
    updateWorkspaceBadges();
    renderRelatedBranches();
    renderAnalysisPanel();
    renderReviewsPanel();
    followLive = true;
    document.getElementById("btn-follow").classList.add("active");
    lastLiveUpdated = 0;
    poll();
  }
}

async function refreshBranches() {
  try {
    const res = await fetch("./api/branches");
    const data = await res.json();
    availableBranches = (data.branches || []).slice().reverse();
    updateBranchTriggerLabel();
    if (branchMenuOpen) {
      renderBranchMenu();
      positionBranchMenu();
    }
    return availableBranches;
  } catch (_) {
    return [];
  }
}

async function loadArchivedBranch(branch) {
  const res = await fetch("./api/branch?name=" + encodeURIComponent(branch));
  const data = await res.json();
  const badge = document.getElementById("status-badge");
  badge.textContent = data.run_status || "archived";
  badge.className = "badge " + (data.run_status === "done" || data.run_status === "completed" ? "done" : "");
  document.getElementById("alert-banner").style.display = "none";
  timeline = data.timeline || [];
  posts = data.posts || [];
  operationGraph = data.operation_graph || null;
  verificationData = data.verification || null;
  markdownReviews = data.markdown_reviews || [];
  relatedBranches = data.related_branches || [];
  analysisTag = "";
  selectedIdx = Math.max(0, timeline.length - 1);
  updateWorkspaceBadges();
  renderRelatedBranches();
  renderPostsDrawer();
  renderAnalysisPanel();
  renderReviewsPanel();
  renderSelectedStep();
}

async function resumeRun() {
  await fetch("./api/resume", { method: "POST", headers: { "X-Vii-Token": API_TOKEN } });
  poll();
}

async function submitReview(branch, targetId, verdict) {
  let correction = null;
  if (verdict === "error") {
    correction = prompt("Minimal generalizing hint for the privileged model:");
    if (correction === null) return;
  }
  await fetch("./api/review", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Vii-Token": API_TOKEN },
    body: JSON.stringify({ branch, target_id: targetId, verdict, correction, reward: verdict === "pass" ? 1.0 : 0.0 })
  });
  alert("Review saved to SivKit branch " + branch);
}

async function poll() {
  if (selectedBranch) return;
  try {
    const res = await fetch("./api/state");
    const st = await res.json();
    liveBranchName = st.branch || "";
    const badge = document.getElementById("status-badge");
    badge.textContent = st.status || "idle";
    badge.className = "badge " + (st.status === "paused_for_human" ? "paused" : (st.status || ""));

    const banner = document.getElementById("alert-banner");
    if (st.human_alert) {
      banner.style.display = "flex";
      document.getElementById("alert-text").textContent =
        `HUMAN ACTION REQUIRED (${st.human_alert.state}): ${st.human_alert.reason}`;
    } else if (st.pending_supervision) {
      banner.style.display = "flex";
      document.getElementById("alert-text").textContent =
        `SUPERVISION NEEDED (${st.pending_supervision.subtask || "step"}): ${st.pending_supervision.reason || "awaiting hint"}`;
    } else {
      banner.style.display = "none";
    }

    // If completely idle with no live frames yet, auto-load the newest archived run once so panel isn't blank
    if (st.status === "idle" && !st.has_frame && !(st.steps || []).length && !autoSelectedArchiveOnce) {
      autoSelectedArchiveOnce = true;
      const branches = await refreshBranches();
      const firstRun = branches.find(b => b.name.startsWith("run/")) || branches[0];
      if (firstRun) {
        selectedBranch = firstRun.name;
        updateBranchTriggerLabel();
        await loadArchivedBranch(selectedBranch);
        return;
      }
    }

    const changed = st.updated_at !== lastLiveUpdated || (st.steps || []).length !== timeline.length;
    lastLiveUpdated = st.updated_at || 0;
    if (changed) {
      timeline = st.steps || [];
      posts = st.posts || [];
      if (followLive && timeline.length > 0) {
        selectedIdx = timeline.length - 1;
      }
      renderPostsDrawer();
      renderSelectedStep();
      if (!timeline.length && st.has_frame) {
        setStageImage("./api/frame.png?t=" + lastLiveUpdated);
      }
    }
  } catch (_) {}
}

document.addEventListener("DOMContentLoaded", () => {
  const img = document.getElementById("vision-img");
  img.addEventListener("load", () => {
    syncSvgBoxToImage();
    renderOverlaysForStep(timeline[selectedIdx]);
  });
  new ResizeObserver(() => syncSvgBoxToImage()).observe(document.getElementById("stage-wrap"));

  const picker = document.getElementById("branch-picker");
  const trigger = document.getElementById("branch-select");
  const searchEl = document.getElementById("branch-search");
  trigger.addEventListener("click", e => {
    e.stopPropagation();
    setBranchMenuOpen(!branchMenuOpen);
  });
  document.addEventListener("click", e => {
    if (branchMenuOpen && picker && !picker.contains(e.target)) {
      setBranchMenuOpen(false);
    }
  });
  window.addEventListener("resize", () => {
    if (branchMenuOpen) positionBranchMenu();
  });
  searchEl.addEventListener("input", () => {
    branchHighlightIdx = 0;
    renderBranchMenu();
  });
  searchEl.addEventListener("keydown", e => {
    const items = getFilteredBranchItems();
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (items.length) {
        branchHighlightIdx = (branchHighlightIdx + 1) % items.length;
        renderBranchMenu();
        const hi = document.querySelector("#branch-options .branch-option.highlighted");
        if (hi) hi.scrollIntoView({ block: "nearest" });
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (items.length) {
        branchHighlightIdx = (branchHighlightIdx - 1 + items.length) % items.length;
        renderBranchMenu();
        const hi = document.querySelector("#branch-options .branch-option.highlighted");
        if (hi) hi.scrollIntoView({ block: "nearest" });
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (items.length && branchHighlightIdx >= 0 && branchHighlightIdx < items.length) {
        chooseBranch(items[branchHighlightIdx].value);
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setBranchMenuOpen(false);
      trigger.focus();
    }
  });

  document.getElementById("btn-refresh").addEventListener("click", () => {
    refreshBranches();
    if (selectedBranch) loadArchivedBranch(selectedBranch);
    else { lastLiveUpdated = 0; poll(); }
  });
  document.getElementById("btn-overlays").addEventListener("click", e => {
    showOverlays = !showOverlays;
    e.currentTarget.classList.toggle("active", showOverlays);
    renderOverlaysForStep(timeline[selectedIdx]);
  });
  document.getElementById("btn-posts").addEventListener("click", () => {
    setDrawerOpen(!document.getElementById("posts-drawer").classList.contains("open"));
  });
  document.getElementById("btn-close-drawer").addEventListener("click", () => setDrawerOpen(false));
  document.getElementById("drawer-backdrop").addEventListener("click", () => setDrawerOpen(false));

  document.getElementById("timeline-slider").addEventListener("input", e => {
    selectStep(Number(e.target.value), false);
  });
  document.getElementById("btn-prev").addEventListener("click", () => selectStep(selectedIdx - 1, false));
  document.getElementById("btn-next").addEventListener("click", () => selectStep(selectedIdx + 1, false));
  document.getElementById("btn-follow").addEventListener("click", e => {
    followLive = !followLive;
    e.currentTarget.classList.toggle("active", followLive);
    if (followLive && timeline.length > 0) {
      selectedIdx = timeline.length - 1;
      renderSelectedStep();
    }
  });

  document.querySelectorAll("#event-filters .filter-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#event-filters .filter-pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.filter || "all";
      renderStepsList();
    });
  });

  document.querySelectorAll(".ws-tab").forEach(btn => {
    btn.addEventListener("click", () => setWorkspaceTab(btn.dataset.wsTab));
  });

  const btnTree = document.getElementById("btn-view-tree");
  const btnFlat = document.getElementById("btn-view-flat");
  if (btnTree && btnFlat) {
    btnTree.addEventListener("click", () => {
      graphViewMode = "tree";
      btnTree.classList.add("active");
      btnFlat.classList.remove("active");
      renderStepsList();
    });
    btnFlat.addEventListener("click", () => {
      graphViewMode = "flat";
      btnFlat.classList.add("active");
      btnTree.classList.remove("active");
      renderStepsList();
    });
  }

  document.getElementById("btn-cite-current")?.addEventListener("click", () => {
    const step = timeline[selectedIdx];
    if (step) openReviewEditorWithSeq(step.seq);
    else { setWorkspaceTab("reviews"); openReviewEditor(null); }
  });
  document.getElementById("btn-new-review")?.addEventListener("click", () => openReviewEditor(null));
  document.getElementById("btn-cancel-review")?.addEventListener("click", () => {
    document.getElementById("rev-editor").classList.remove("open");
    editingReviewId = null;
  });
  document.getElementById("btn-save-review")?.addEventListener("click", saveMarkdownReview);
  document.querySelectorAll("#rev-author-group [data-author]").forEach(btn => {
    btn.addEventListener("click", () => setReviewAuthor(btn.dataset.author));
  });
  document.getElementById("btn-insert-seq")?.addEventListener("click", () => {
    const step = timeline[selectedIdx];
    const seq = step ? step.seq : 1;
    const bodyEl = document.getElementById("rev-body");
    const cur = bodyEl.value;
    bodyEl.value = cur + (cur && !cur.endsWith(" ") && !cur.endsWith("\\n") ? " " : "") + `[[seq:${seq}]] `;
    bodyEl.focus();
  });
  document.getElementById("btn-toggle-preview")?.addEventListener("click", e => {
    const prev = document.getElementById("rev-preview");
    const open = prev.style.display !== "block";
    prev.style.display = open ? "block" : "none";
    e.currentTarget.classList.toggle("active", open);
    if (open) {
      renderMarkdownInto(prev, document.getElementById("rev-body").value, selectedBranch || liveBranchName);
    }
  });

  document.addEventListener("keydown", e => {
    if (e.key === "Escape") {
      if (branchMenuOpen) {
        setBranchMenuOpen(false);
        return;
      }
      setDrawerOpen(false);
      return;
    }
    if (branchMenuOpen) return;
    if (e.target && (e.target.tagName === "INPUT" && e.target.type !== "range" || e.target.tagName === "TEXTAREA")) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); selectStep(selectedIdx - 1, false); }
    else if (e.key === "ArrowRight") { e.preventDefault(); selectStep(selectedIdx + 1, false); }
  });

  refreshBranches();
  poll();
  setInterval(poll, 1200);
});
</script>
</body>
</html>
"""


def _find_related_branches(
    archive: TrajectoryArchive, branch_name: str
) -> list[dict[str, str]]:
    """Find SivKit branches linked to ``branch_name`` (parent run or counterfactual forks)."""
    related: list[dict[str, str]] = []
    all_branches = [b["name"] for b in archive.list_branches()]

    # If this is a forked branch like ``privileged/run/feed_gather/.../abc123``, link its parent
    if "/" in branch_name and not branch_name.startswith("run/"):
        parts = branch_name.split("/")
        if len(parts) >= 3:
            candidate_parent = "/".join(parts[1:-1])
            if candidate_parent in all_branches:
                related.append(
                    {
                        "name": candidate_parent,
                        "relation": "parent",
                        "label": f"Parent run ({parts[0]} fork)",
                    }
                )

    # Link any counterfactual / privileged branches forked from this branch
    needle = f"/{branch_name}/"
    for other in all_branches:
        if other == branch_name:
            continue
        if needle in other:
            prefix = other.split("/", 1)[0]
            related.append(
                {
                    "name": other,
                    "relation": "fork",
                    "label": f"{prefix} fork",
                }
            )
    return related


def _build_operation_graph(
    branch_name: str,
    timeline: list[dict[str, Any]],
    *,
    verification: dict[str, Any] | None = None,
    step_reviews_by_target: dict[str, list[dict[str, Any]]] | None = None,
    markdown_reviews: list[dict[str, Any]] | None = None,
    related_branches: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build a 3-level hierarchical operation graph for a visual trajectory.

    - Level 0: Visual Frame / KV-Checkpoint groups (grouped by shared viewport frame blob)
    - Level 1: Main trajectory steps on that frame (assess, detect, plan, extract, scroll)
    - Level 2: Anchored sub-operations under each step (KV-checkpointed atomic verifiers,
      SivKit step reviews, and backlinks from Markdown supervisor reviews citing that step)
    """
    ver_by_seq: dict[int, dict[str, Any]] = {}
    if isinstance(verification, dict):
        for r in verification.get("results") or []:
            try:
                ver_by_seq[int(r["seq"])] = r
            except Exception:  # noqa: BLE001
                continue

    # Index Markdown review mentions by referenced seq
    md_mentions_by_seq: dict[int, list[dict[str, Any]]] = {}
    for rev in markdown_reviews or []:
        for ref in rev.get("refs") or []:
            r_seq = ref.get("seq")
            r_branch = ref.get("branch") or branch_name
            if r_seq is not None and r_branch == branch_name:
                md_mentions_by_seq.setdefault(int(r_seq), []).append(
                    {
                        "review_id": rev.get("id", ""),
                        "title": rev.get("title", "Supervisor Review"),
                        "author": rev.get("author", "supervisor"),
                    }
                )

    frames: list[dict[str, Any]] = []
    current_frame: dict[str, Any] | None = None

    for idx, step in enumerate(timeline):
        seq = int(step.get("seq", idx))
        step_name = str(step.get("name", ""))
        blob = str(step.get("image_blob") or "")
        cat = str((step.get("tool_viz") or {}).get("category") or "other")

        start_new_frame = (
            current_frame is None
            or (
                blob
                and current_frame["image_blob"]
                and blob != current_frame["image_blob"]
            )
            or (step_name == "assess_page_state" and len(current_frame["nodes"]) > 0)
        )
        if start_new_frame:
            current_frame = {
                "frame_index": len(frames) + 1,
                "image_blob": blob,
                "first_step_index": idx,
                "first_seq": seq,
                "last_seq": seq,
                "nodes": [],
                "flagged_count": 0,
                "verifier_count": 0,
            }
            frames.append(current_frame)
        elif not current_frame["image_blob"] and blob:
            current_frame["image_blob"] = blob
        current_frame["last_seq"] = seq

        children: list[dict[str, Any]] = []
        ver_res = ver_by_seq.get(seq)
        step_flagged = False
        if ver_res is not None:
            ext = ver_res.get("extracted") or {}
            verifiers = ver_res.get("verifiers") or {}
            mistakes = list(ver_res.get("mistakes") or [])
            if mistakes:
                step_flagged = True
                current_frame["flagged_count"] += 1
            for vname, vmeta in VERIFIER_CATALOG.items():
                vdata = verifiers.get(vname)
                if not isinstance(vdata, dict):
                    continue
                parsed = vdata.get("parsed") or {}
                parse_ok = bool(vdata.get("parse_ok"))
                if vname == "verify_post_header":
                    ok = parse_ok and parsed.get("has_header") is True
                elif vname == "verify_ad_cues":
                    ok = parse_ok and bool(parsed.get("is_ad", False)) == bool(
                        ext.get("is_ad", False)
                    )
                elif vname == "verify_title_is_card_headline":
                    ok = parse_ok and parsed.get("is_card_headline") is not False
                elif vname == "verify_body_not_omitted":
                    ok = parse_ok and parsed.get("body_omitted") is not True
                else:
                    ok = parse_ok
                reason = str(parsed.get("reason") or "").strip()
                if vname == "verify_ad_cues" and parsed.get("cues"):
                    cues_s = ", ".join(str(c) for c in parsed["cues"])
                    reason = f"Cues: {cues_s}. {reason}".strip()
                children.append(
                    {
                        "kind": "verifier",
                        "name": vname,
                        "short_name": vmeta["short_name"],
                        "ok": ok,
                        "kv_hit": bool(vdata.get("checkpoint_hit")),
                        "status_label": (
                            vmeta["pass_label"] if ok else vmeta["fail_label"]
                        ),
                        "detail": reason,
                        "caught_silently": bool(ver_res.get("caught_silently")),
                    }
                )
                current_frame["verifier_count"] += 1

        # Attach SivKit Review entities recorded on this step's assistant message
        asst_id = str(step.get("assistant_message_id") or "")
        for rev_ent in (step_reviews_by_target or {}).get(asst_id, []):
            children.append(
                {
                    "kind": "step_review",
                    "verdict": rev_ent.get("verdict", "pending"),
                    "correction": rev_ent.get("correction") or "",
                    "created_at": rev_ent.get("created_at") or "",
                }
            )

        # Attach bidirectional Markdown review backlinks citing this step
        seen_rev_ids: set[str] = set()
        for mention in md_mentions_by_seq.get(seq, []):
            rid = mention["review_id"]
            if rid in seen_rev_ids:
                continue
            seen_rev_ids.add(rid)
            children.append(
                {
                    "kind": "md_mention",
                    "review_id": rid,
                    "title": mention["title"],
                    "author": mention["author"],
                }
            )

        current_frame["nodes"].append(
            {
                "step_index": idx,
                "seq": seq,
                "name": step_name,
                "category": cat,
                "is_error": bool(step.get("is_error", False)),
                "flagged": step_flagged,
                "mistakes": list(ver_res.get("mistakes") or []) if ver_res else [],
                "summary": str(step.get("result_text") or "")[:120],
                "children": children,
            }
        )

    return {
        "frame_count": len(frames),
        "frames": frames,
        "related_branches": list(related_branches or []),
    }


def _read_branch_payload(
    archive: TrajectoryArchive,
    name: str,
    *,
    analysis_store: AnalysisStore | None = None,
) -> dict[str, Any]:
    """Convert a SivKit VCS branch snapshot into timeline + graph + analysis + reviews."""
    snap = archive.read_branch(name)
    entities = snap["entities"]
    runs = [e for e in entities if e.get("type_name") == "Run"]
    tcs = sorted(
        [e for e in entities if e.get("type_name") == "ToolCall"],
        key=lambda x: x.get("seq", 0),
    )
    trs = {e.get("call_id"): e for e in entities if e.get("type_name") == "ToolResult"}
    msgs = [e for e in entities if e.get("type_name") == "Message"]
    revs = [e for e in entities if e.get("type_name") == "Review"]
    step_reviews_by_target: dict[str, list[dict[str, Any]]] = {}
    for rv in revs:
        tid = str(rv.get("target_id") or "")
        if tid:
            step_reviews_by_target.setdefault(tid, []).append(rv)

    user_by_bucket = {m["seq"] // 10: m for m in msgs if m.get("role") == "user"}
    asst_by_bucket = {m["seq"] // 10: m for m in msgs if m.get("role") == "assistant"}

    timeline: list[dict[str, Any]] = []
    posts: list[dict[str, Any]] = []
    latest_img = ""
    last_full_frame_blob = ""

    for tc in tcs:
        bucket = tc["seq"] // 10
        tr = trs.get(tc.get("call_id"), {})
        umsg = user_by_bucket.get(bucket, {})
        amsg = asst_by_bucket.get(bucket, {})
        atts = umsg.get("attachments") or []
        img_blob = atts[0].get("path", "") if atts else ""
        step_name = str(tc.get("name", ""))
        if img_blob:
            latest_img = img_blob
            if step_name in (
                "assess_page_state",
                "detect_visible_posts",
                "plan_frame_action",
            ):
                last_full_frame_blob = img_blob
        display_blob = img_blob or last_full_frame_blob

        raw_args = tc.get("arguments", "{}")
        try:
            args_dict = (
                json.loads(raw_args)
                if isinstance(raw_args, str)
                else dict(raw_args or {})
            )
        except Exception:  # noqa: BLE001
            args_dict = {}
        result_text = str(tr.get("text", ""))
        asst_text = str(amsg.get("text", ""))
        viz = build_tool_viz(step_name, args_dict, result_text, asst_text)

        out_atts = tr.get("attachments") or []
        step_idx = len(timeline)
        timeline.append(
            {
                "seq": bucket,
                "name": step_name,
                "arguments": args_dict,
                "result_text": result_text,
                "image_blob": display_blob,
                "assistant_message_id": amsg.get("id", ""),
                "assistant_text": asst_text,
                "is_error": bool(tr.get("is_error", False)),
                "tool_viz": viz,
            }
        )

        if step_name == "extract_post" and viz.get("post_preview"):
            prev = dict(viz["post_preview"])
            prev["step_index"] = step_idx
            prev["media_crops"] = [
                {"blob_path": a.get("path", "")}
                for a in out_atts
                if isinstance(a, dict) and a.get("path")
            ]
            posts.append(prev)

    store = analysis_store or AnalysisStore(archive.root_dir)
    verification = store.load_verification(name)
    if isinstance(verification, dict):
        # Enrich taxonomy items with latest calm catalog descriptions
        enriched_tax = []
        for item in verification.get("mistake_taxonomy") or []:
            tag = str(item.get("tag") or "")
            cat = MISTAKE_CATALOG.get(tag, {})
            enriched_tax.append(
                {
                    **item,
                    "label": cat.get("label") or item.get("label") or tag,
                    "summary": item.get("summary") or cat.get("summary") or "",
                    "ladder_level": cat.get("ladder_level")
                    or item.get("ladder_level")
                    or "L1 Context",
                    "fix_approach": cat.get("fix_approach")
                    or item.get("fix_approach")
                    or "",
                }
            )
        verification = {
            **verification,
            "mistake_taxonomy": enriched_tax,
            "verifier_catalog": VERIFIER_CATALOG,
        }

    markdown_reviews = store.list_reviews(name)
    related_branches = _find_related_branches(archive, name)
    operation_graph = _build_operation_graph(
        name,
        timeline,
        verification=verification,
        step_reviews_by_target=step_reviews_by_target,
        markdown_reviews=markdown_reviews,
        related_branches=related_branches,
    )

    return {
        "branch": name,
        "commit_count": snap["commit_count"],
        "run_status": runs[-1].get("status", "") if runs else "",
        "metrics": runs[-1].get("metrics") if runs else None,
        "latest_image_blob": latest_img,
        "timeline": timeline,
        "posts": posts,
        "verification": verification,
        "markdown_reviews": markdown_reviews,
        "related_branches": related_branches,
        "operation_graph": operation_graph,
    }


def create_inspector_app(
    state: AgentVisionState,
    archive: TrajectoryArchive | None = None,
    *,
    archive_dir: str | Path | None = None,
    live_upstream_url: str | None = None,
) -> FastAPI:
    """Create the FastAPI Agent Vision app (standalone or mounted at ``/agent-vision``).

    When ``archive`` is omitted and ``archive_dir`` is provided, each archive read opens
    a fresh short-lived ``TrajectoryArchive`` so long-lived hosts (like Vii's desktop
    server) immediately see new branches written by external CLI/scheduled runs.
    """
    app = FastAPI(title="Vii Agent Vision Inspector")
    upstream = live_upstream_url.rstrip("/") if live_upstream_url else None
    resolved_archive_dir = (
        Path(archive_dir)
        if archive_dir is not None
        else (archive.root_dir if archive is not None else None)
    )

    def _with_archive(fn, *, read_only: bool = True):
        if archive is not None and not read_only:
            try:
                return fn(archive)
            except Exception as exc:  # noqa: BLE001
                if "StoreThreadViolation" not in type(exc).__name__:
                    raise
        if resolved_archive_dir is not None:
            fresh = TrajectoryArchive(resolved_archive_dir)
            try:
                return fn(fresh)
            finally:
                fresh.close()
        if archive is not None:
            return fn(archive)
        return None

    async def _try_upstream_get(path: str) -> httpx.Response | None:
        if not upstream or state.status != "idle":
            return None
        try:
            async with httpx.AsyncClient(timeout=0.45) as client:
                r = await client.get(f"{upstream}{path}")
                if r.status_code == 200:
                    return r
        except Exception:  # noqa: BLE001
            return None
        return None

    def _check_token(x_vii_token: str | None) -> bool:
        return bool(
            x_vii_token and secrets.compare_digest(x_vii_token, state.api_token)
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_doc = _DASHBOARD_HTML.replace("__VII_API_TOKEN__", state.api_token)
        return HTMLResponse(
            content=html_doc,
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; img-src 'self' data:; "
                    "style-src 'unsafe-inline'; script-src 'unsafe-inline'"
                )
            },
        )

    @app.get("/api/state")
    async def api_state() -> Response:
        up = await _try_upstream_get("/api/state")
        if up is not None:
            try:
                up_data = up.json()
                if up_data.get("status") != "idle" or up_data.get("has_frame"):
                    return JSONResponse(up_data)
            except Exception:  # noqa: BLE001
                pass
        return JSONResponse(
            {
                "workflow": state.workflow,
                "branch": state.branch,
                "model_key": state.model_key,
                "mode": state.mode,
                "status": state.status,
                "human_alert": state.human_alert,
                "pending_supervision": state.pending_supervision,
                "has_frame": bool(state.latest_overlay_png or state.latest_raw_png),
                "latest_assessment": state.latest_assessment,
                "latest_scroll": state.latest_scroll,
                "steps": state.steps[-120:],
                "posts": state.posts,
                "updated_at": state.updated_at,
            }
        )

    @app.get("/api/frame.png")
    async def api_frame() -> Response:
        up = await _try_upstream_get("/api/frame.png")
        if up is not None:
            return Response(content=up.content, media_type="image/png")
        img_bytes = state.latest_raw_png or state.latest_overlay_png
        if not img_bytes:
            return Response(status_code=404)
        return Response(content=img_bytes, media_type="image/png")

    @app.get("/api/frame/{frame_id}.png")
    async def api_frame_by_id(frame_id: int) -> Response:
        up = await _try_upstream_get(f"/api/frame/{frame_id}.png")
        if up is not None:
            return Response(content=up.content, media_type="image/png")
        img_bytes = state.get_live_frame(frame_id)
        if not img_bytes:
            return Response(status_code=404)
        return Response(content=img_bytes, media_type="image/png")

    @app.get("/api/blob/{blob_path:path}")
    async def api_blob(blob_path: str) -> Response:
        if resolved_archive_dir is not None:
            from sivkit.storage.blob_store import BlobStore

            fp = BlobStore(resolved_archive_dir / "blobs").get_path(blob_path)
            if fp is None or not fp.is_file():
                return Response(status_code=404)
            return Response(
                content=fp.read_bytes(),
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=3600, immutable"},
            )
        return Response(status_code=404)

    @app.post("/api/resume")
    async def api_resume(x_vii_token: str | None = Header(default=None)) -> Response:
        if not _check_token(x_vii_token):
            return JSONResponse(
                {"status": "error", "error_message": "Invalid token"}, status_code=403
            )
        state.clear_human_alert_and_resume()
        return JSONResponse({"status": "ok"})

    @app.post("/api/review")
    async def api_review(
        payload: ReviewPayload,
        x_vii_token: str | None = Header(default=None),
    ) -> Response:
        if not _check_token(x_vii_token):
            return JSONResponse(
                {"status": "error", "error_message": "Invalid token"}, status_code=403
            )
        res = _with_archive(
            lambda a: a.record_review(
                payload.branch,
                target_id=payload.target_id,
                verdict=payload.verdict,
                correction=payload.correction,
                reward=payload.reward,
            ),
            read_only=False,
        )
        if res is None:
            return JSONResponse(
                {"status": "error", "error_message": "Archive not attached"},
                status_code=400,
            )
        return JSONResponse({"status": "ok", **res})

    @app.get("/api/supervision/pending")
    async def api_supervision_pending() -> Response:
        up = await _try_upstream_get("/api/supervision/pending")
        if up is not None:
            return JSONResponse(up.json())
        return JSONResponse(
            {
                "pending": state.pending_supervision,
                "status": state.status,
                "branch": state.branch,
            }
        )

    @app.post("/api/supervision/resolve")
    async def api_supervision_resolve(
        payload: SupervisionDecisionPayload,
        x_vii_token: str | None = Header(default=None),
    ) -> Response:
        if not _check_token(x_vii_token):
            return JSONResponse(
                {"status": "error", "error_message": "Invalid token"}, status_code=403
            )
        ok = state.resolve_supervision_decision(payload.model_dump())
        if not ok:
            return JSONResponse(
                {"status": "error", "error_message": "No pending supervision check"},
                status_code=409,
            )
        return JSONResponse({"status": "ok"})

    @app.get("/api/branches")
    async def api_branches() -> dict[str, Any]:
        branches = _with_archive(lambda a: a.list_branches()) or []
        summaries: dict[str, Any] = {}
        if resolved_archive_dir is not None:
            summaries = AnalysisStore(resolved_archive_dir).branch_summaries()
        enriched = [{**b, "analysis": summaries.get(b["name"])} for b in branches]
        return {"branches": enriched}

    @app.get("/api/branch")
    async def api_branch(name: str) -> Response:
        store = (
            AnalysisStore(resolved_archive_dir)
            if resolved_archive_dir is not None
            else None
        )
        payload = _with_archive(
            lambda a: _read_branch_payload(a, name, analysis_store=store)
        )
        if payload is None:
            return JSONResponse({"error": "Archive not attached"}, status_code=400)
        return JSONResponse(payload)

    @app.get("/api/branch/reviews")
    async def api_branch_reviews(name: str) -> Response:
        if resolved_archive_dir is None:
            return JSONResponse({"error": "Archive not attached"}, status_code=400)
        store = AnalysisStore(resolved_archive_dir)
        return JSONResponse({"branch": name, "reviews": store.list_reviews(name)})

    @app.post("/api/branch/reviews")
    async def api_save_branch_review(
        payload: MarkdownReviewPayload,
        x_vii_token: str | None = Header(default=None),
    ) -> Response:
        if not _check_token(x_vii_token):
            return JSONResponse(
                {"status": "error", "error_message": "Invalid token"}, status_code=403
            )
        if resolved_archive_dir is None:
            return JSONResponse(
                {"status": "error", "error_message": "Archive not attached"},
                status_code=400,
            )
        store = AnalysisStore(resolved_archive_dir)
        saved = store.save_review(
            payload.branch,
            title=payload.title,
            body=payload.body,
            author=payload.author,
            tags=payload.tags,
            review_id=payload.review_id,
        )
        return JSONResponse({"status": "ok", "review": saved})

    @app.delete("/api/branch/reviews/{review_id}")
    async def api_delete_branch_review(
        review_id: str,
        branch: str,
        x_vii_token: str | None = Header(default=None),
    ) -> Response:
        if not _check_token(x_vii_token):
            return JSONResponse(
                {"status": "error", "error_message": "Invalid token"}, status_code=403
            )
        if resolved_archive_dir is None:
            return JSONResponse(
                {"status": "error", "error_message": "Archive not attached"},
                status_code=400,
            )
        deleted = AnalysisStore(resolved_archive_dir).delete_review(branch, review_id)
        return JSONResponse({"status": "ok", "deleted": deleted})

    return app


def run_inspector_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
) -> None:
    state = AgentVisionState()
    app = create_inspector_app(state, archive_dir=archive_dir)
    uvicorn.run(app, host=host, port=port, log_level="info")

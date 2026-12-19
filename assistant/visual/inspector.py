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

from assistant.visual.archive import DEFAULT_ARCHIVE_DIR, TrajectoryArchive
from assistant.visual.models import (
    CapturedFrame,
    DetectedPostRegion,
    ExtractedPost,
    PageStateAssessment,
    ScrollEstimate,
)
from assistant.visual.subtasks import extract_json_obj as extract_json_object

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
      max-height: 760px;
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

  <section class="below">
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
    </div>

    <div class="card">
      <div class="card-hdr">
        <h3>Trajectory Events</h3>
        <div class="filters" id="event-filters">
          <button class="filter-pill active" data-filter="all">All</button>
          <button class="filter-pill" data-filter="vlm">VLM</button>
          <button class="filter-pill" data-filter="extract">Extract</button>
          <button class="filter-pill" data-filter="planner">Planner</button>
          <button class="filter-pill" data-filter="action">Act/Scroll</button>
        </div>
      </div>
      <div id="steps-list"></div>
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
let selectedIdx = 0;
let followLive = true;
let showOverlays = true;
let activeFilter = "all";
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

function renderStepsList() {
  const listEl = document.getElementById("steps-list");
  listEl.replaceChildren();
  timeline.forEach((step, idx) => {
    const cat = (step.tool_viz && step.tool_viz.category) || "other";
    if (activeFilter !== "all" && cat !== activeFilter) return;
    const row = el("div", "step-row" + (idx === selectedIdx ? " selected" : ""));
    row.style.borderLeftColor = stepColor(step);
    row.appendChild(el("span", "seq", `#${step.seq}`));
    row.appendChild(el("span", "name", step.name));
    row.appendChild(el("span", "sum", step.result_text || step.summary || ""));
    row.addEventListener("click", () => selectStep(idx, false));
    listEl.appendChild(row);
  });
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
  const items = [{ value: "", label: "● Live Session", isLive: true }];
  availableBranches.forEach(b => {
    items.push({ value: b.name, label: b.name, isLive: false });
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
    const btn = el("button", cls, item.label);
    btn.type = "button";
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
    btn.title = item.label;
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
  selectedIdx = Math.max(0, timeline.length - 1);
  renderPostsDrawer();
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

  document.querySelectorAll(".filter-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.filter || "all";
      renderStepsList();
    });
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


def _read_branch_payload(archive: TrajectoryArchive, name: str) -> dict[str, Any]:
    """Convert a SivKit VCS branch snapshot into timeline + tool_viz + structured posts."""
    snap = archive.read_branch(name)
    entities = snap["entities"]
    runs = [e for e in entities if e.get("type_name") == "Run"]
    tcs = sorted(
        [e for e in entities if e.get("type_name") == "ToolCall"],
        key=lambda x: x.get("seq", 0),
    )
    trs = {e.get("call_id"): e for e in entities if e.get("type_name") == "ToolResult"}
    msgs = [e for e in entities if e.get("type_name") == "Message"]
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

    return {
        "branch": name,
        "commit_count": snap["commit_count"],
        "run_status": runs[-1].get("status", "") if runs else "",
        "metrics": runs[-1].get("metrics") if runs else None,
        "latest_image_blob": latest_img,
        "timeline": timeline,
        "posts": posts,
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
        branches = _with_archive(lambda a: a.list_branches())
        return {"branches": branches or []}

    @app.get("/api/branch")
    async def api_branch(name: str) -> Response:
        payload = _with_archive(lambda a: _read_branch_payload(a, name))
        if payload is None:
            return JSONResponse({"error": "Archive not attached"}, status_code=400)
        return JSONResponse(payload)

    return app


def run_inspector_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
) -> None:
    state = AgentVisionState()
    app = create_inspector_app(state, archive_dir=archive_dir)
    uvicorn.run(app, host=host, port=port, log_level="info")

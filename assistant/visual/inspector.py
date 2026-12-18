"""Live Agent Vision inspector dashboard, annotated overlay renderer, and human alert bridge."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import secrets
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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

    # Draw subtle 0..1000 vertical ruler ticks on right edge for visual debugging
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

    # Top status ribbon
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


@dataclass
class AgentVisionState:
    """In-memory live state shared between a running workflow and the inspector HTTP UI."""

    workflow: str = ""
    branch: str = ""
    model_key: str = ""
    status: str = "idle"  # idle | running | paused_for_human | done | error
    human_alert: dict[str, Any] | None = None
    latest_overlay_png: bytes = b""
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

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the workflow's event loop so cross-thread Resume wakes it safely."""
        self._loop = loop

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
        self.latest_overlay_png = png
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

    def add_post(self, post: ExtractedPost) -> None:
        self.posts.append(post.to_dict())
        self.updated_at = time.time()

    def add_step(self, step_summary: dict[str, Any]) -> None:
        self.steps.append(step_summary)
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
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Vii Agent Vision Inspector</title>
  <style>
    body { margin:0; font-family: system-ui, sans-serif; background:#0f131a; color:#e5eaf2; }
    header { display:flex; align-items:center; justify-content:space-between; padding:12px 18px; background:#171d27; border-bottom:1px solid #283142; }
    .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#253044; }
    .badge.paused { background:#b91c1c; color:#fff; }
    .badge.running { background:#1d4ed8; color:#fff; }
    .badge.done { background:#15803d; color:#fff; }
    #alert-banner { display:none; padding:14px 18px; background:#991b1b; color:#fff; font-weight:600; align-items:center; justify-content:space-between; }
    #alert-banner button { background:#fff; color:#991b1b; border:none; border-radius:6px; padding:8px 14px; font-weight:700; cursor:pointer; }
    .grid { display:grid; grid-template-columns: 1.45fr 1fr; gap:14px; padding:14px; }
    .card { background:#171d27; border:1px solid #263041; border-radius:10px; padding:12px; }
    h3 { margin:0 0 10px 0; font-size:14px; color:#9fb0c7; text-transform:uppercase; letter-spacing:.04em; }
    #vision-img { width:100%; border-radius:6px; border:1px solid #2a3447; background:#0b0e14; min-height:240px; object-fit:contain; }
    .post { border:1px solid #283245; border-radius:8px; padding:10px; margin-bottom:10px; background:#121720; }
    .post img { max-width:100%; max-height:180px; border-radius:6px; margin-top:6px; display:block; }
    .meta { font-size:12px; color:#8fa0b8; margin-bottom:4px; }
    .step { border-left:3px solid #3b82f6; padding:6px 10px; margin-bottom:8px; background:#121720; border-radius:4px; font-size:13px; }
    .step-actions { margin-top:6px; display:flex; gap:6px; }
    .step-actions button { font-size:11px; padding:3px 8px; border-radius:4px; border:1px solid #334155; background:#1e293b; color:#e2e8f0; cursor:pointer; }
    .step-actions button.pass { border-color:#16a34a; color:#86efac; }
    .step-actions button.err { border-color:#dc2626; color:#fca5a5; }
  </style>
</head>
<body>
  <header>
    <div><strong>Vii Agent Vision</strong> <span id="meta-info" style="color:#8fa0b8;margin-left:10px;font-size:13px;"></span></div>
    <div style="display:flex;align-items:center;gap:10px;">
      <select id="branch-select" style="background:#10151e;color:#e5eaf2;border:1px solid #334155;border-radius:6px;padding:4px 8px;font-size:12px;">
        <option value="">Live Session</option>
      </select>
      <span id="status-badge" class="badge">idle</span>
    </div>
  </header>
  <div id="alert-banner">
    <span id="alert-text">HUMAN ACTION REQUIRED</span>
    <button onclick="resumeRun()">I completed it — Resume</button>
  </div>
  <div class="grid">
    <div class="card">
      <h3>Live Viewport & Grounding Overlay</h3>
      <img id="vision-img" alt="No frame yet"/>
      <h3 style="margin-top:14px;">Trajectory Steps & Supervision</h3>
      <div id="steps"></div>
    </div>
    <div class="card">
      <h3>Extracted Posts (<span id="post-count">0</span>)</h3>
      <div id="posts"></div>
    </div>
  </div>
<script>
const API_TOKEN = "__VII_API_TOKEN__";
let lastUpdated = 0;
let selectedBranch = "";
async function refreshBranches() {
  try {
    const res = await fetch('/api/branches');
    const data = await res.json();
    const sel = document.getElementById('branch-select');
    const current = sel.value;
    sel.replaceChildren();
    const liveOpt = document.createElement('option');
    liveOpt.value = '';
    liveOpt.textContent = 'Live Session';
    sel.appendChild(liveOpt);
    (data.branches || []).slice().reverse().forEach(b => {
      const opt = document.createElement('option');
      opt.value = b.name;
      opt.textContent = b.name;
      sel.appendChild(opt);
    });
    sel.value = current;
  } catch (e) {}
}
async function loadArchivedBranch(branch) {
  const res = await fetch('/api/branch?name=' + encodeURIComponent(branch));
  const data = await res.json();
  document.getElementById('meta-info').textContent = `ARCHIVE | ${branch} | commits=${data.commit_count}`;
  const badge = document.getElementById('status-badge');
  badge.textContent = data.run_status || 'archived';
  badge.className = 'badge ' + (data.run_status === 'done' ? 'done' : '');
  document.getElementById('alert-banner').style.display = 'none';
  if (data.latest_image_blob) {
    document.getElementById('vision-img').src = '/api/blob/' + encodeURI(data.latest_image_blob);
  }
  const stepsEl = document.getElementById('steps');
  stepsEl.replaceChildren();
  (data.timeline || []).forEach(s => {
    const row = el('div', 'step');
    const hdr = el('div');
    hdr.appendChild(el('strong', null, `Step ${s.seq}: ${s.name}`));
    hdr.appendChild(document.createTextNode(` — ${s.result_text || ''}`));
    row.appendChild(hdr);
    if (s.image_blob) {
      const linkBtn = el('button', null, 'View Frame');
      linkBtn.style.marginTop = '4px';
      linkBtn.addEventListener('click', () => {
        document.getElementById('vision-img').src = '/api/blob/' + encodeURI(s.image_blob);
      });
      row.appendChild(linkBtn);
    }
    if (s.assistant_message_id) {
      const actions = el('div', 'step-actions');
      const btnPass = el('button', 'pass', 'Pass');
      btnPass.addEventListener('click', () => submitReview(branch, s.assistant_message_id, 'pass'));
      const btnErr = el('button', 'err', 'Error + Hint');
      btnErr.addEventListener('click', () => submitReview(branch, s.assistant_message_id, 'error'));
      actions.appendChild(btnPass);
      actions.appendChild(btnErr);
      row.appendChild(actions);
    }
    stepsEl.appendChild(row);
  });
  const postsEl = document.getElementById('posts');
  postsEl.replaceChildren();
  const extracts = (data.timeline || []).filter(s => s.name === 'extract_post');
  document.getElementById('post-count').textContent = String(extracts.length);
  extracts.forEach((s, i) => {
    const card = el('div', 'post');
    card.appendChild(el('div', 'meta', `#${i+1} · ${s.result_text || ''}`));
    const pre = el('div', null, s.assistant_text || '');
    pre.style.fontSize = '12px';
    pre.style.whiteSpace = 'pre-wrap';
    card.appendChild(pre);
    postsEl.appendChild(card);
  });
}
document.addEventListener('DOMContentLoaded', () => {
  const sel = document.getElementById('branch-select');
  sel.addEventListener('change', () => {
    selectedBranch = sel.value;
    if (selectedBranch) loadArchivedBranch(selectedBranch);
    else { lastUpdated = 0; poll(); }
  });
  refreshBranches();
});
async function resumeRun() {
  await fetch('/api/resume', { method: 'POST', headers: {'X-Vii-Token': API_TOKEN} });
  poll();
}
async function submitReview(branch, targetId, verdict) {
  let correction = null;
  if (verdict === 'error') {
    correction = prompt('Minimal generalizing hint for the privileged model:');
    if (correction === null) return;
  }
  await fetch('/api/review', {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Vii-Token': API_TOKEN},
    body: JSON.stringify({ branch, target_id: targetId, verdict, correction, reward: verdict === 'pass' ? 1.0 : 0.0 })
  });
  alert('Review saved to SivKit VCS branch ' + branch);
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
async function poll() {
  if (selectedBranch) return;
  try {
    const res = await fetch('/api/state');
    const st = await res.json();
    document.getElementById('meta-info').textContent = `${st.workflow || '-'} | ${st.model_key || '-'} | ${st.branch || ''}`;
    const badge = document.getElementById('status-badge');
    badge.textContent = st.status;
    badge.className = 'badge ' + (st.status === 'paused_for_human' ? 'paused' : st.status);
    const banner = document.getElementById('alert-banner');
    if (st.human_alert) {
      banner.style.display = 'flex';
      document.getElementById('alert-text').textContent = `HUMAN ACTION REQUIRED (${st.human_alert.state}): ${st.human_alert.reason}`;
    } else {
      banner.style.display = 'none';
    }
    if (st.has_frame && st.updated_at !== lastUpdated) {
      document.getElementById('vision-img').src = '/api/frame.png?t=' + st.updated_at;
    }
    lastUpdated = st.updated_at;

    document.getElementById('post-count').textContent = String(st.posts.length);
    const postsEl = document.getElementById('posts');
    postsEl.replaceChildren();
    st.posts.forEach((p, i) => {
      const card = el('div', 'post');
      card.appendChild(el('div', 'meta', `#${i+1} · ${p.author || 'Unknown'} · ${p.timestamp_text || ''}`));
      const titleDiv = el('div');
      titleDiv.appendChild(el('strong', null, p.title || ''));
      card.appendChild(titleDiv);
      const bodyDiv = el('div', null, p.body_text || '');
      bodyDiv.style.marginTop = '4px';
      bodyDiv.style.fontSize = '13px';
      bodyDiv.style.whiteSpace = 'pre-wrap';
      card.appendChild(bodyDiv);
      (p.media_crops || []).forEach(c => {
        if (c && typeof c.blob_path === 'string' && c.blob_path.length > 0 && !c.blob_path.includes('..')) {
          const im = document.createElement('img');
          im.src = '/api/blob/' + encodeURI(c.blob_path);
          card.appendChild(im);
        }
      });
      postsEl.appendChild(card);
    });

    const stepsEl = document.getElementById('steps');
    stepsEl.replaceChildren();
    st.steps.slice().reverse().forEach(s => {
      const row = el('div', 'step');
      const hdr = el('div');
      hdr.appendChild(el('strong', null, `Step ${s.seq}: ${s.name}`));
      hdr.appendChild(document.createTextNode(` — ${s.summary || ''}`));
      row.appendChild(hdr);
      if (s.target_id) {
        const actions = el('div', 'step-actions');
        const btnPass = el('button', 'pass', 'Pass');
        btnPass.addEventListener('click', () => submitReview(st.branch, s.target_id, 'pass'));
        const btnErr = el('button', 'err', 'Error + Hint');
        btnErr.addEventListener('click', () => submitReview(st.branch, s.target_id, 'error'));
        actions.appendChild(btnPass);
        actions.appendChild(btnErr);
        row.appendChild(actions);
      }
      stepsEl.appendChild(row);
    });
  } catch (e) {}
}
setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""


def create_inspector_app(
    state: AgentVisionState,
    archive: TrajectoryArchive | None = None,
) -> FastAPI:
    app = FastAPI(title="Vii Agent Vision Inspector")

    def _check_token(x_vii_token: str | None) -> bool:
        return bool(
            x_vii_token and secrets.compare_digest(x_vii_token, state.api_token)
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html = _DASHBOARD_HTML.replace("__VII_API_TOKEN__", state.api_token)
        return HTMLResponse(
            content=html,
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; img-src 'self' data:; "
                    "style-src 'unsafe-inline'; script-src 'unsafe-inline'"
                )
            },
        )

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return {
            "workflow": state.workflow,
            "branch": state.branch,
            "model_key": state.model_key,
            "status": state.status,
            "human_alert": state.human_alert,
            "has_frame": bool(state.latest_overlay_png),
            "latest_assessment": state.latest_assessment,
            "latest_scroll": state.latest_scroll,
            "steps": state.steps[-50:],
            "posts": state.posts,
            "updated_at": state.updated_at,
        }

    @app.get("/api/frame.png")
    async def api_frame() -> Response:
        if not state.latest_overlay_png:
            return Response(status_code=404)
        return Response(content=state.latest_overlay_png, media_type="image/png")

    @app.get("/api/blob/{blob_path:path}")
    async def api_blob(blob_path: str) -> Response:
        if archive is None:
            return Response(status_code=404)
        fp = archive.resolve_blob_path(blob_path)
        if fp is None or not fp.is_file():
            return Response(status_code=404)
        return Response(content=fp.read_bytes(), media_type="image/png")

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
        if archive is None:
            return JSONResponse(
                {"status": "error", "error_message": "Archive not attached"},
                status_code=400,
            )
        res = archive.record_review(
            payload.branch,
            target_id=payload.target_id,
            verdict=payload.verdict,
            correction=payload.correction,
            reward=payload.reward,
        )
        return JSONResponse({"status": "ok", **res})

    @app.get("/api/supervision/pending")
    async def api_supervision_pending() -> dict[str, Any]:
        return {
            "pending": state.pending_supervision,
            "status": state.status,
            "branch": state.branch,
        }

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
        if archive is None:
            return {"branches": []}
        return {"branches": archive.list_branches()}

    @app.get("/api/branch")
    async def api_branch(name: str) -> Response:
        if archive is None:
            return JSONResponse({"error": "Archive not attached"}, status_code=400)
        snap = archive.read_branch(name)
        entities = snap["entities"]
        runs = [e for e in entities if e.get("type_name") == "Run"]
        tcs = sorted(
            [e for e in entities if e.get("type_name") == "ToolCall"],
            key=lambda x: x.get("seq", 0),
        )
        trs = {
            e.get("call_id"): e for e in entities if e.get("type_name") == "ToolResult"
        }
        msgs = [e for e in entities if e.get("type_name") == "Message"]
        user_by_bucket = {m["seq"] // 10: m for m in msgs if m.get("role") == "user"}
        asst_by_bucket = {
            m["seq"] // 10: m for m in msgs if m.get("role") == "assistant"
        }
        timeline = []
        latest_img = ""
        for tc in tcs:
            bucket = tc["seq"] // 10
            tr = trs.get(tc.get("call_id"), {})
            umsg = user_by_bucket.get(bucket, {})
            amsg = asst_by_bucket.get(bucket, {})
            atts = umsg.get("attachments") or []
            img_blob = atts[0].get("path", "") if atts else ""
            if img_blob:
                latest_img = img_blob
            timeline.append(
                {
                    "seq": bucket,
                    "name": tc.get("name", ""),
                    "arguments": tc.get("arguments", "{}"),
                    "result_text": tr.get("text", ""),
                    "image_blob": img_blob,
                    "assistant_message_id": amsg.get("id", ""),
                    "assistant_text": amsg.get("text", ""),
                }
            )
        return JSONResponse(
            {
                "branch": name,
                "commit_count": snap["commit_count"],
                "run_status": runs[-1].get("status", "") if runs else "",
                "metrics": runs[-1].get("metrics") if runs else None,
                "latest_image_blob": latest_img,
                "timeline": timeline,
            }
        )

    return app


def run_inspector_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    archive_dir: str | Path = DEFAULT_ARCHIVE_DIR,
) -> None:
    archive = TrajectoryArchive(archive_dir)
    state = AgentVisionState()
    app = create_inspector_app(state, archive=archive)
    uvicorn.run(app, host=host, port=port, log_level="info")

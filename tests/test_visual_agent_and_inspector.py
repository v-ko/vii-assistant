"""Tests for upgraded Agent Vision inspector, Vii /agent-vision mount, Row B VLM Frame Planner, and stall recovery."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from assistant.visual.archive import TrajectoryArchive
from assistant.visual.curator_bridge import CuratorBridge
from assistant.visual.inspector import (
    AgentVisionState,
    build_tool_viz,
    create_inspector_app,
)
from assistant.visual.models import CapturedFrame, CompactMemoryState
from assistant.visual.subtasks import (
    anomalies_plan_frame_action,
    get_subtask_spec,
    parse_plan_frame_action,
    score_plan_frame_action,
)
from assistant.visual.supervision import (
    LiveSupervisionGate,
    audit_branch,
    compare_run_branches,
)
from assistant.visual.workflow import VisualWorkflowRunner

os.environ["VII_DISABLE_DESKTOP_ALERTS"] = "1"


def _make_textured_frame(
    offset_y: int = 0, w: int = 640, h: int = 480
) -> CapturedFrame:
    """Create a richly textured synthetic feed frame that shifts vertically with ``offset_y``."""
    img = Image.new("RGB", (w, h), (245, 247, 250))
    draw = ImageDraw.Draw(img)
    # Top nav bar
    draw.rectangle([0, 0, w, 40], fill=(30, 41, 59))
    for i in range(6):
        y0 = 60 + i * 180 - offset_y
        if y0 + 140 < 40 or y0 > h:
            continue
        col = (220 - (i * 25) % 90, 230 - (i * 15) % 80, 245)
        draw.rectangle(
            [90, y0, w - 90, y0 + 145], fill=col, outline=(100, 116, 139), width=2
        )
        for stripe in range(4):
            sy = y0 + 20 + stripe * 28
            draw.line(
                [(110, sy), (w - 130 - (i * 17 + stripe * 19) % 120, sy)],
                fill=(51, 65, 85),
                width=4,
            )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return CapturedFrame(
        png_bytes=buf.getvalue(),
        raw_width=w,
        raw_height=h,
        logical_width=w,
        logical_height=h,
        dpr=1.0,
        timestamp=0.0,
    )


class _ScriptedSurface:
    def __init__(self, *, allow_scroll: bool = True) -> None:
        self.offset_y = 0
        self.allow_scroll = allow_scroll
        self.actions: list[tuple[str, Any]] = []

    async def open_url(self, url: str) -> None:
        self.actions.append(("open_url", url))

    async def capture(self) -> CapturedFrame:
        return _make_textured_frame(self.offset_y)

    async def wait_visual_settle(self, **kwargs) -> CapturedFrame:
        return _make_textured_frame(self.offset_y)

    async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None:
        self.actions.append(("scroll", delta_y))
        if self.allow_scroll:
            # delta_y < 0 scrolls down -> increases offset_y
            self.offset_y = max(0, self.offset_y + (-1 if delta_y < 0 else 1) * 180)

    async def click(self, x: int, y: int, button: str = "left") -> None:
        self.actions.append(("click", (x, y)))

    async def press_key(self, key: str, modifiers=None) -> None:
        self.actions.append(("press_key", key))
        if key == "Escape":
            self.offset_y += 20  # simulate overlay dismissal changing frame

    async def probe_link_at(self, x: int, y: int) -> str:
        slot = (self.offset_y + y) // 160
        return f"https://www.reddit.com/r/LocalLLaMA/comments/abc{slot:03d}/demo_post/"

    async def close(self) -> None:
        pass


class _ScriptedVlm:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self._checkpoints: set[str] = set()

    async def create_checkpoint(self, cp_id, messages, images, **kwargs):
        self._checkpoints.add(cp_id)
        return {"status": "ok", "stored": True, "checkpoint_id": cp_id}

    async def delete_checkpoint(self, cp_id):
        self._checkpoints.discard(cp_id)
        return {"status": "ok"}

    async def generate(self, messages, images, **kwargs):
        q_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                for c in m.get("content", []):
                    if c.get("type") == "text":
                        q_text = c.get("text", "")
                        break
                if q_text:
                    break
        cp = kwargs.get("checkpoint_id")
        hit = bool(cp and cp in self._checkpoints)
        self.calls.append({"question": q_text, "checkpoint_id": cp, "cache_hit": hit})
        reply_text = self._handler(q_text, len(self.calls))
        return {"status": "success", "text": reply_text, "cache_hit": hit}


def test_plan_frame_action_subtask_contract():
    spec = get_subtask_spec("plan_frame_action")
    assert spec.max_prompt_chars >= len(spec.default_prompt)

    parsed, ok = parse_plan_frame_action(
        '{"action": "extract", "bbox": [120, 140, 880, 520], "reason": "top complete post"}'
    )
    assert ok and parsed is not None
    assert parsed["action"] == "extract"
    assert anomalies_plan_frame_action(parsed, "", {}) == []

    passed, score, _ = score_plan_frame_action(
        parsed,
        {
            "expected_action": "extract",
            "gt_bbox_0_1000": [110, 130, 890, 530],
            "min_iou": 0.6,
        },
    )
    assert passed and score > 0.8

    # Narrow carousel card flagged as anomaly
    narrow, ok2 = parse_plan_frame_action(
        '{"action": "extract", "bbox": [100, 200, 260, 500], "reason": "carousel"}'
    )
    assert ok2
    assert "carousel_narrow_card" in anomalies_plan_frame_action(narrow, "", {})

    # Forbidden bbox fails scorer
    bad_ok, _, reason = score_plan_frame_action(
        parsed,
        {
            "expected_action": "extract",
            "forbidden_bboxes": [[120, 140, 880, 520]],
        },
    )
    assert not bad_ok and "forbidden" in reason


def test_build_tool_viz_and_inspector_endpoints(tmp_path: Path):
    viz_det = build_tool_viz(
        "detect_visible_posts",
        {},
        "Detected 2",
        json.dumps(
            {
                "posts": [
                    {"bbox": [100, 120, 900, 420], "completeness": "complete"},
                    {"bbox": [100, 450, 900, 980], "completeness": "clipped_bottom"},
                ]
            }
        ),
    )
    assert viz_det["kind"] == "detect"
    assert len(viz_det["boxes"]) == 2
    assert viz_det["boxes"][1]["dashed"] is True

    viz_plan = build_tool_viz(
        "plan_frame_action",
        {},
        "scroll down 40%",
        json.dumps({"action": "scroll", "direction": "down", "fraction": 0.4}),
    )
    assert viz_plan["kind"] == "planner"
    assert viz_plan["scroll"]["direction"] == "down"

    viz_ext = build_tool_viz(
        "extract_post",
        {"post_url": "https://reddit.com/r/x/comments/zz123/t/", "post_id": "zz123"},
        "ok",
        json.dumps(
            {
                "is_ad": True,
                "author": "u/sponsor",
                "title": "Ad Headline",
                "body_text": "Promo body",
                "vote_count": "1.2k",
                "title_bbox": [50, 80, 700, 160],
            }
        ),
    )
    assert viz_ext["post_preview"]["is_ad"] is True
    assert viz_ext["post_preview"]["post_id"] == "zz123"
    assert any(b["text"] == "Promoted" for b in viz_ext["badges"])

    # Live per-step frame ring + HTML rendering
    archive = TrajectoryArchive(tmp_path / "traj")
    state = AgentVisionState(workflow="feed_gather", status="running")
    frame = _make_textured_frame(0)
    state.update_frame(frame)
    state.add_step(
        {
            "seq": 1,
            "name": "plan_frame_action",
            "summary": "extract post",
            "assistant_text": json.dumps(
                {"action": "extract", "bbox": [100, 120, 900, 420], "reason": "top"}
            ),
        },
        frame_png=frame.png_bytes,
    )
    app = create_inspector_app(state, archive=archive)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "timeline-slider" in r_html.text
    assert "posts-drawer" in r_html.text
    assert "viz-svg" in r_html.text
    assert 'id="branch-menu"' in r_html.text
    assert "<select" not in r_html.text

    st_data = client.get("/api/state").json()
    assert len(st_data["steps"]) == 1
    fid = st_data["steps"][0]["frame_id"]
    assert client.get(f"/api/frame/{fid}.png").status_code == 200
    archive.close()


def test_desktop_app_mounts_agent_vision_and_view_state_url():
    from assistant.server.desktop_server import create_desktop_app

    app = create_desktop_app(mount_web_app=False)
    client = TestClient(app, base_url="http://127.0.0.1")
    resp = client.get("/agent-vision/")
    assert resp.status_code == 200
    assert "timeline-slider" in resp.text
    assert "Agent Vision" in resp.text


@pytest.mark.asyncio
async def test_agent_mode_collects_posts_and_marks_ads(tmp_path: Path):
    archive = TrajectoryArchive(tmp_path / "traj")
    bridge = CuratorBridge(tmp_path / "out", push_enabled=False)
    surface = _ScriptedSurface(allow_scroll=True)

    planner_calls = {"n": 0}
    extract_calls = {"n": 0}

    def handler(q: str, call_idx: int) -> str:
        if "Classify the current browser screenshot" in q:
            return json.dumps(
                {"state": "feed_ready", "confidence": 0.95, "reason": "feed visible"}
            )
        if "COMPACT MEMORY STATE" in q:
            planner_calls["n"] += 1
            n = planner_calls["n"]
            if n == 1:
                return json.dumps(
                    {
                        "action": "extract",
                        "bbox": [140, 125, 860, 420],
                        "reason": "first post",
                    }
                )
            if n == 2:
                return json.dumps(
                    {
                        "action": "extract",
                        "bbox": [140, 500, 860, 795],
                        "reason": "promoted ad below",
                    }
                )
            if n == 3:
                return json.dumps(
                    {
                        "action": "scroll",
                        "direction": "down",
                        "fraction": 0.40,
                        "reason": "next cards",
                    }
                )
            return json.dumps({"action": "done", "reason": "all done"})
        if "close-up crop of ONE social post" in q:
            extract_calls["n"] += 1
            if extract_calls["n"] == 1:
                return json.dumps(
                    {
                        "is_ad": False,
                        "author": "r/LocalLLaMA",
                        "timestamp_text": "2 hr. ago",
                        "vote_count": "412",
                        "title": "Qwen3-VL 4B visual steering test",
                        "body_text": "Works on one frame with compact memory.",
                        "title_bbox": [40, 60, 820, 150],
                        "media_bboxes": [],
                    }
                )
            return json.dumps(
                {
                    "is_ad": True,
                    "author": "u/cloud_sponsor",
                    "timestamp_text": "",
                    "vote_count": "",
                    "title": "Try Sponsored GPU Cloud",
                    "body_text": "Fast GPUs for inference.",
                    "title_bbox": [40, 60, 760, 150],
                    "media_bboxes": [],
                }
            )
        return json.dumps({"ok": True})

    vlm = _ScriptedVlm(handler)
    runner = VisualWorkflowRunner(
        surface=surface,
        vlm=vlm,
        archive=archive,
        bridge=bridge,
        model_key="qwen3_vl_4b",
        pace_delay_s=0.0,
    )
    res = await runner.run_feed_gather(
        url="https://www.reddit.com",
        platform="reddit",
        source_name="reddit",
        target_posts=3,
        max_steps=10,
        mode="agent",
    )

    assert res.status == "end_of_feed"
    assert len(res.posts) == 2
    assert res.posts[0].is_ad is False
    assert res.posts[0].vote_count_num == 412
    assert res.posts[1].is_ad is True  # Ad kept and explicitly marked!
    assert res.kv_cache_hits >= 2  # Planner reused Step 4 KV checkpoint!

    audit = audit_branch(archive, res.branch_name)
    assert audit["mode"] == "agent"
    assert "plan_frame_action" in audit["by_subtask"]
    assert audit["by_subtask"]["plan_frame_action"]["clean"] == 4

    # Inspector /api/branch exposes structured posts + tool_viz for archived agent branch
    app = create_inspector_app(AgentVisionState(), archive=archive)
    client = TestClient(app)
    br = client.get(f"/api/branch?name={res.branch_name}").json()
    assert len(br["posts"]) == 2
    assert br["posts"][1]["is_ad"] is True
    assert any(s["name"] == "plan_frame_action" for s in br["timeline"])

    # Paired A/B branch comparison helper
    cmp = compare_run_branches(archive, res.branch_name, res.branch_name)
    assert cmp["delta_b_minus_a"]["posts_collected"] == 0
    archive.close()


@pytest.mark.asyncio
async def test_agent_stall_recovery_memory_warning_then_live_supervisor(tmp_path: Path):
    """Stall triggers Tier 1 memory warning retries -> Tier 2 Live Supervisor hint (NEVER simple fallback)."""
    archive = TrajectoryArchive(tmp_path / "traj")
    bridge = CuratorBridge(tmp_path / "out", push_enabled=False)
    surface = _ScriptedSurface(allow_scroll=False)  # scroll moves 0px!
    vision_state = AgentVisionState()
    gate = LiveSupervisionGate(
        mode="on-anomaly", timeout_s=5.0, vision_state=vision_state
    )

    seen_stall_warnings: list[str] = []
    seen_supervisor_hints: list[str] = []

    def handler(q: str, call_idx: int) -> str:
        if "Classify the current browser screenshot" in q:
            return json.dumps(
                {"state": "feed_ready", "confidence": 0.95, "reason": "ready"}
            )
        if "COMPACT MEMORY STATE" in q:
            if "STALL WARNING:" in q:
                seen_stall_warnings.append(q)
            if "SUPERVISOR HINT:" in q:
                seen_supervisor_hints.append(q)
                return json.dumps(
                    {"action": "done", "reason": "followed supervisor hint to stop"}
                )
            # Keep trying scroll down (which moves 0px) until supervisor intervenes
            return json.dumps(
                {
                    "action": "scroll",
                    "direction": "down",
                    "fraction": 0.4,
                    "reason": "try scrolling",
                }
            )
        return json.dumps({})

    async def _resolve_supervisor():
        for _ in range(100):
            if vision_state.pending_supervision is not None:
                vision_state.resolve_supervision_decision(
                    {
                        "action": "retry_privileged",
                        "privileged_hint": "Feed is at bottom; emit done.",
                    }
                )
                return
            await asyncio.sleep(0.02)

    vlm = _ScriptedVlm(handler)
    runner = VisualWorkflowRunner(
        surface=surface,
        vlm=vlm,
        archive=archive,
        bridge=bridge,
        vision_state=vision_state,
        supervision_gate=gate,
        model_key="qwen3_vl_4b",
        pace_delay_s=0.0,
    )
    resolver_task = asyncio.create_task(_resolve_supervisor())
    res = await runner.run_feed_gather(
        url="https://www.reddit.com",
        target_posts=3,
        max_steps=8,
        mode="agent",
    )
    await resolver_task

    assert res.status == "end_of_feed"
    assert len(seen_stall_warnings) == 2  # Tier 1 gave exactly 2 on-policy retries
    assert len(seen_supervisor_hints) == 1  # Tier 2 escalated to Live Supervisor!
    # Verify NO silent fallback to Row A detect_visible_posts occurred
    assert not any(
        "Identify every visible social post" in c["question"] for c in vlm.calls
    )
    archive.close()


@pytest.mark.asyncio
async def test_agent_stall_escalates_like_captcha_when_no_supervisor(tmp_path: Path):
    """Without a live supervisor or interactive human resume, 3 stalls stop cleanly as 'stalled'."""
    archive = TrajectoryArchive(tmp_path / "traj")
    bridge = CuratorBridge(tmp_path / "out", push_enabled=False)
    surface = _ScriptedSurface(allow_scroll=False)
    vision_state = AgentVisionState()

    def handler(q: str, call_idx: int) -> str:
        if "Classify the current browser screenshot" in q:
            return json.dumps(
                {"state": "feed_ready", "confidence": 0.95, "reason": "ready"}
            )
        return json.dumps(
            {
                "action": "scroll",
                "direction": "down",
                "fraction": 0.4,
                "reason": "stuck",
            }
        )

    runner = VisualWorkflowRunner(
        surface=surface,
        vlm=_ScriptedVlm(handler),
        archive=archive,
        bridge=bridge,
        vision_state=vision_state,
        interactive_human_resume=False,
        pace_delay_s=0.0,
    )
    res = await runner.run_feed_gather(
        url="https://www.reddit.com",
        target_posts=3,
        max_steps=8,
        mode="agent",
    )
    assert res.status == "stalled"
    assert vision_state.human_alert is not None
    archive.close()


@pytest.mark.asyncio
async def test_vlm_client_load_model_unloads_previous_and_fails_fast_if_stuck(
    monkeypatch,
):
    from assistant.visual.vlm_client import VlmClient

    client = VlmClient("http://127.0.0.1:19999")
    calls: list[tuple[str, Any]] = []
    status_seq = [
        {"model": {"state": "loaded", "model_key": "qwen3_6_35b_a3b_gguf"}},
        # After first POST, still stuck on old model
        {"model": {"state": "loaded", "model_key": "qwen3_6_35b_a3b_gguf"}},
        # After forced unload + retry POST, finally switches!
        {"model": {"state": "loaded", "model_key": "qwen3_vl_4b"}},
    ]

    async def fake_status():
        calls.append(("status", None))
        return status_seq.pop(0) if len(status_seq) > 1 else status_seq[0]

    async def fake_unload():
        calls.append(("unload", None))
        return {"status": "ok"}

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "accepted"}

    class _FakeAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            calls.append(("post", json))
            return _FakeResp()

    monkeypatch.setattr(client, "status", fake_status)
    monkeypatch.setattr(client, "unload_model", fake_unload)
    monkeypatch.setattr(
        "assistant.visual.vlm_client.httpx.AsyncClient", _FakeAsyncClient
    )

    st = await client.load_model(
        "qwen3_vl_4b",
        wait=True,
        timeout_s=5.0,
        switch_stall_s=0.0,
        poll_interval_s=0.01,
    )
    assert st["model_key"] == "qwen3_vl_4b"
    assert [c[0] for c in calls].count("unload") == 2  # initial unload + stall retry
    assert [c[0] for c in calls].count("post") == 2


def test_pick_available_port_falls_back_when_occupied():
    import socket

    from assistant.visual.cli import _pick_available_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]
        picked = _pick_available_port("127.0.0.1", busy_port, max_tries=5)
        assert picked is not None
        assert picked != busy_port
        assert picked > busy_port


def test_anchor_y_scroll_parsing_landing_scorer_and_spatial_memory():
    # Downward anchored scroll: bring y=755 up to y=90
    parsed, ok = parse_plan_frame_action(
        '{"action": "scroll", "anchor_y": 755, "target_y": 90, "reason": "frame clipped card"}'
    )
    assert ok and parsed is not None
    assert parsed["direction"] == "down"
    assert parsed["anchor_y"] == 755 and parsed["target_y"] == 90
    assert abs(parsed["fraction"] - 0.665) < 0.005

    # Geometric landing validation passes when next header at y=755 lands at y=90
    ok_land, score, msg = score_plan_frame_action(
        parsed,
        {
            "expected_action": "scroll",
            "expected_direction": "down",
            "next_header_y_0_1000": 755,
            "target_landing_y_range": [60, 180],
        },
    )
    assert ok_land and score == 1.0 and "landed_y=90" in msg

    # Upward anchored scroll: anchor_y < target_y
    up_parsed, up_ok = parse_plan_frame_action(
        '{"action": "scroll", "anchor_y": 120, "target_y": 480, "reason": "recover overshot header"}'
    )
    assert up_ok and up_parsed is not None
    assert up_parsed["direction"] == "up"

    # Spatial memory projects consumed y-bottom across OpenCV scroll shift
    mem = CompactMemoryState(goal="test", target_posts=5)
    mem.extracted_bboxes_this_frame.append([200, 150, 800, 897])
    assert "[200, 150, 800, 897]" in mem.render_prompt_block()
    mem.apply_scroll_shift(dy_px=400.0, frame_height_px=1000)
    assert mem.extracted_bboxes_this_frame == []
    assert mem.already_read_above_y_0_1000 == 497
    assert "above y≈497" in mem.render_prompt_block()

    # SVG tool viz exposes anchor_y and target_y
    viz = build_tool_viz(
        "plan_frame_action",
        {},
        "scroll",
        '{"action": "scroll", "anchor_y": 755, "target_y": 90}',
    )
    assert viz["scroll"]["anchor_y"] == 755
    assert viz["scroll"]["target_y"] == 90


@pytest.mark.asyncio
async def test_supervisor_hint_never_truncated_and_degenerate_bbox_diagnosed():
    from assistant.visual.steps import plan_frame_action

    mem = CompactMemoryState(goal="Collect 30 posts", target_posts=30)
    for i in range(5):
        mem.recent_posts.append(
            {
                "id": f"id_{i}",
                "author": f"r/subreddit_with_long_name_{i}",
                "title": "A fairly verbose title to push total length way over max_chars "
                + str(i),
                "is_ad": "post",
            }
        )
    mem.stall_warning = "Retry 1/2: Degenerate zero-area bbox [238,340,700,340]"
    mem.supervisor_hint = 'SCROLL DOWN NOW: {"action":"scroll","anchor_y":360,"target_y":80,"reason":"reveal next"}'
    rendered = mem.render_prompt_block(max_chars=360)
    assert mem.stall_warning in rendered
    assert mem.supervisor_hint in rendered

    seen_temps: list[float] = []

    class _DegenerateVlm:
        async def generate(self, messages, images, **kwargs):
            seen_temps.append(
                kwargs.get("generation_params", {}).get("temperature", -1)
            )
            return {
                "status": "success",
                "text": '{"action": "extract", "bbox": [238, 340, 700, 340], "reason": "bad"}',
            }

    act, _ = await plan_frame_action(
        _DegenerateVlm(),
        _make_textured_frame(0),
        mem,
        temperature=0.25,
    )
    assert not act.parse_ok
    assert "Degenerate zero-area bbox" in act.reason
    assert seen_temps == [0.25]


def test_inspector_operation_graph_analysis_markdown_reviews_and_terminal_expand(
    tmp_path: Path,
):
    from assistant.app.view_state import AppViewState
    from assistant.components.terminal_window.view_state import TerminalViewState
    from assistant.visual.analysis_store import AnalysisStore, extract_trajectory_refs

    # 1. Trajectory ref extraction from free-form Markdown
    refs = extract_trajectory_refs(
        "Check [[seq:2|Adobe ad]], [[post:2]], [[branch:run/feed_gather/other]], "
        "and [link](vii-traj://run/feed_gather/b1#seq=2&subtask=extract_post).",
        default_branch="run/feed_gather/b1",
    )
    assert any(r["seq"] == 2 and r["kind"] == "step" for r in refs)
    assert any(r["seq"] == 2 and r["kind"] == "post" for r in refs)
    assert any(
        r["kind"] == "branch" and r["branch"] == "run/feed_gather/other" for r in refs
    )

    # 2. Seed an archived branch + privileged fork + verification analysis + Markdown review
    archive = TrajectoryArchive(tmp_path / "traj")
    branch, req_id, run_id = archive.start_run_branch(
        workflow="feed_gather", model="qwen3_vl_4b"
    )
    blob = archive.save_blob(_make_textured_frame(1).png_bytes, width=640, height=400)
    archive.record_step(
        branch,
        run_id=run_id,
        seq=1,
        step_name="assess_page_state",
        response_text='{"state": "feed_ready", "confidence": 0.99, "reason": "ok"}',
        result_text="feed_ready (0.99)",
        input_attachments=[blob],
    )
    archive.record_step(
        branch,
        run_id=run_id,
        seq=2,
        step_name="extract_post",
        tool_arguments={"post_bbox": [200, 100, 700, 500]},
        response_text='{"author": "", "title": "Strategic Supply Agreement", "body_text": "", "is_ad": false}',
        result_text="extracted Strategic Supply Agreement",
        input_attachments=[blob],
    )
    archive.finish_run(branch, request_id=req_id, run_id=run_id, status="done")
    fork_branch = archive.fork_privileged_branch(branch, label="privileged")

    store = AnalysisStore(tmp_path / "traj")
    store.save_verification(
        branch,
        {
            "branch": branch,
            "run_model": "qwen3_vl_4b",
            "verifier_model": "qwen3_vl_4b",
            "policy_version": "v0007_detect_clipping_compact_json",
            "posts_verified": 1,
            "posts_clean_vlm": 0,
            "vlm_clean_rate": 0.0,
            "posts_with_vlm_mistakes": 1,
            "silent_misses_caught": 1,
            "kv_hits": 4,
            "kv_attempts": 4,
            "elapsed_s": 3.2,
            "mistake_taxonomy": [
                {
                    "tag": "missed_ad",
                    "count": 1,
                    "source": "vlm_verifier",
                    "severity": "high",
                }
            ],
            "results": [
                {
                    "seq": 2,
                    "unit_id": f"{branch}:step_2",
                    "extracted": {
                        "author": "",
                        "title": "Strategic Supply Agreement",
                        "is_ad": False,
                    },
                    "mistakes": ["headerless_clipped_top", "missed_ad"],
                    "heuristic_anomalies": [],
                    "caught_silently": True,
                    "verifiers": {
                        "verify_post_header": {
                            "parse_ok": True,
                            "checkpoint_hit": True,
                            "parsed": {"has_header": False, "reason": "header clipped"},
                        },
                        "verify_ad_cues": {
                            "parse_ok": True,
                            "checkpoint_hit": True,
                            "parsed": {
                                "is_ad": True,
                                "cues": ["View More", "adobe.com"],
                                "reason": "CTA visible",
                            },
                        },
                    },
                }
            ],
        },
    )

    state = AgentVisionState()
    app = create_inspector_app(state, archive=archive)
    client = TestClient(app)

    # Save a free-form Markdown review via POST /api/branch/reviews
    post_resp = client.post(
        "/api/branch/reviews",
        headers={"X-Vii-Token": state.api_token},
        json={
            "branch": branch,
            "title": "Post-run audit",
            "author": "manager",
            "tags": ["ad-cues"],
            "body": "Look at [[seq:2|Adobe ad]] — clipped top caused missed ad cue.",
        },
    )
    assert post_resp.status_code == 200
    saved_rev = post_resp.json()["review"]
    assert saved_rev["author"] == "manager"

    # /api/branches carries verification + review summaries
    br_list = client.get("/api/branches").json()["branches"]
    br_entry = next(b for b in br_list if b["name"] == branch)
    assert br_entry["analysis"]["has_verification"] is True
    assert br_entry["analysis"]["flagged_count"] == 1
    assert br_entry["analysis"]["review_count"] == 1

    # /api/branch builds hierarchical operation_graph + related_branches + backlinks
    payload = client.get("/api/branch", params={"name": branch}).json()
    graph = payload["operation_graph"]
    assert graph["frame_count"] == 1
    step2 = next(n for n in graph["frames"][0]["nodes"] if n["seq"] == 2)
    assert step2["flagged"] is True
    ver_children = [c for c in step2["children"] if c["kind"] == "verifier"]
    md_children = [c for c in step2["children"] if c["kind"] == "md_mention"]
    assert len(ver_children) == 2 and all(c["kv_hit"] for c in ver_children)
    assert len(md_children) == 1 and md_children[0]["title"] == "Post-run audit"
    assert any(
        r["name"] == fork_branch and r["relation"] == "fork"
        for r in payload["related_branches"]
    )

    # Delete review works with token
    del_resp = client.delete(
        f"/api/branch/reviews/{saved_rev['id']}",
        params={"branch": branch},
        headers={"X-Vii-Token": state.api_token},
    )
    assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
    archive.close()

    # 3. TerminalViewState expanded toggle
    tvs = TerminalViewState(AppViewState())
    seen: list[bool] = []
    tvs.expanded_changed.connect(seen.append)
    assert tvs.expanded is False
    tvs.toggleExpanded()
    assert tvs.expanded is True
    tvs.toggleExpanded()
    assert tvs.expanded is False
    assert seen == [True, False]


@pytest.mark.asyncio
async def test_calibrated_scroller_decomposes_large_agent_jumps_for_opencv_odometry():
    """Regression for 11:00 Row B stall: 77% viewport jump must split into measurable sub-steps."""
    import hashlib
    import io

    import numpy as np
    from PIL import Image, ImageDraw

    from assistant.visual.models import CapturedFrame
    from assistant.visual.scroll import CalibratedVisualScroller

    # Build a richly textured 2400px-tall synthetic feed canvas so every 860px slice has unique texture
    rng = np.random.default_rng(42)
    canvas_arr = rng.integers(30, 225, size=(2400, 800, 3), dtype=np.uint8)
    canvas = Image.fromarray(canvas_arr)
    draw = ImageDraw.Draw(canvas)
    for y in range(40, 2360, 120):
        draw.rectangle([140, y, 660, y + 80], outline=(255, 255, 255), width=3)
        draw.text((160, y + 20), f"POST CARD #{y}", fill=(255, 240, 120))

    class _RealisticScrollSurface:
        def __init__(self, px_per_unit: float = 0.5) -> None:
            self.offset_y = 0.0
            self.px_per_unit = px_per_unit
            self.scroll_calls: list[int] = []

        def _capture(self) -> CapturedFrame:
            top = int(round(max(0.0, min(2400 - 860, self.offset_y))))
            crop = canvas.crop((0, top, 800, top + 860))
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            png = buf.getvalue()
            return CapturedFrame(
                png_bytes=png,
                raw_width=800,
                raw_height=860,
                logical_width=800,
                logical_height=860,
                dpr=1.0,
                timestamp=0.0,
                sha256=hashlib.sha256(png).hexdigest(),
            )

        async def scroll(self, lx: int, ly: int, delta_y: int, *, steps: int = 4):
            self.scroll_calls.append(delta_y)
            # delta_y < 0 scrolls down (increases offset_y)
            self.offset_y = max(
                0.0, min(2400 - 860, self.offset_y - delta_y * self.px_per_unit)
            )

        async def wait_visual_settle(self) -> CapturedFrame:
            return self._capture()

    surf = _RealisticScrollSurface(px_per_unit=0.5)
    f0 = surf._capture()
    scroller = CalibratedVisualScroller(max_step_viewport_ratio=0.80, max_delta_y=1600)

    # Request the exact 77.3% jump (~665px on 860px viewport) that stalled Row B before
    out = await scroller.scroll_down(surf, f0, desired_px=665.0)
    assert len(surf.scroll_calls) >= 2  # decomposed into measurable sub-steps
    assert out.estimate.status == "moved"
    assert out.stalled is False
    assert abs(out.estimate.dy_px - surf.offset_y) <= 8.0
    assert out.estimate.dy_px > 500.0
    assert abs(scroller.px_per_unit - 0.5) < 0.05

    # Small scroll <= 42% viewport stays single-shot (1 scroll call)
    prev_calls = len(surf.scroll_calls)
    out2 = await scroller.scroll_down(surf, out.frame_after, desired_px=240.0)
    assert len(surf.scroll_calls) == prev_calls + 1
    assert out2.estimate.status == "moved"
    assert abs(out2.estimate.dy_px - 240.0) <= 10.0


@pytest.mark.asyncio
async def test_replay_step_privileged_preserves_plan_frame_action_memory_block(
    tmp_path: Path,
):
    """Regression: plan_frame_action replays must keep COMPACT MEMORY STATE for replay & eval."""
    from assistant.visual.registry import PolicyRegistry
    from assistant.visual.supervision import replay_step_privileged
    from assistant.visual.validation import ValidationStore, compose_example_prompt

    archive = TrajectoryArchive(tmp_path / "traj")
    branch, req_id, run_id = archive.start_run_branch(
        workflow="feed_gather", model="qwen3_vl_4b"
    )
    frame = _make_textured_frame(2)
    blob = archive.save_blob(
        frame.png_bytes, width=frame.raw_width, height=frame.raw_height
    )
    memory_block = (
        "COMPACT MEMORY STATE (1-frame steering — 0..1000 vertical grid):\n"
        "- Goal: Collect 30 posts from Reddit (2/30 collected)\n"
        "- Prior-frame content above y≈240 was already read (skip partial tails above it)."
    )
    archive.record_step(
        branch,
        run_id=run_id,
        seq=9,
        step_name="plan_frame_action",
        prompt_text=(
            "OLD PLANNER TEMPLATE referencing COMPACT MEMORY STATE below.\n\n"
            f"{memory_block}"
        ),
        response_text='{"action": "extract", "bbox": [242, 80, 703, 234], "reason": "bad tail"}',
        result_text="extract [242, 80, 703, 234]",
        input_attachments=[blob],
    )
    archive.finish_run(branch, request_id=req_id, run_id=run_id, status="done")

    seen_prompts: list[str] = []

    class _MockVlm:
        async def status(self):
            return {
                "model": {
                    "state": "loaded",
                    "model_key": "gui_owl_1_5_4b",
                    "adapter": None,
                }
            }

        async def load_model(self, *a, **kw):
            return {"state": "loaded"}

        async def generate(self, messages, images, **kw):
            seen_prompts.append(messages[-1]["content"][0]["text"])
            return {
                "status": "success",
                "text": '{"action": "scroll", "anchor_y": 240, "target_y": 80, "reason": "skip read tail"}',
            }

    reg = PolicyRegistry(tmp_path / "policy")
    store = ValidationStore(tmp_path / "policy")
    res = await replay_step_privileged(
        archive,
        _MockVlm(),  # type: ignore[arg-type]
        branch,
        seq=9,
        privileged_hint="Skip clipped tails above already_read_above_y.",
        policy=reg.get_active(),
        store=store,
        register_example=True,
    )
    archive.close()

    assert seen_prompts and "COMPACT MEMORY STATE (" in seen_prompts[0]
    assert (
        "OLD PLANNER TEMPLATE" not in seen_prompts[0]
    )  # no duplicated prompt instructions
    assert "Prior-frame content above y≈240" in seen_prompts[0]
    assert res["privileged"]["passed"] is True

    ex = store.get_example(res["registered_example_id"])
    assert ex is not None
    assert ex.prompt_override.startswith("COMPACT MEMORY STATE (")
    composed = compose_example_prompt(
        "plan_frame_action", "NEW CANDIDATE PLANNER", ex.prompt_override
    )
    assert composed.startswith("NEW CANDIDATE PLANNER\n\nCOMPACT MEMORY STATE (")

    # Also verify no-op scroll (|anchor_y - target_y| < 30) gives actionable feedback instead of malformed JSON
    from assistant.visual.models import CompactMemoryState
    from assistant.visual.steps import plan_frame_action

    class _NoopScrollVlm:
        async def generate(self, messages, images, **kw):
            return {
                "status": "success",
                "text": '{"action": "scroll", "anchor_y": 79, "target_y": 80, "reason": "tiny"}',
            }

    noop_act, _ = await plan_frame_action(
        _NoopScrollVlm(),  # type: ignore[arg-type]
        frame,
        CompactMemoryState(goal="test", target_posts=5),
    )
    assert not noop_act.parse_ok
    assert "No-op scroll" in noop_act.reason


@pytest.mark.asyncio
async def test_extract_post_flat_media_bboxes_and_vlm_client_503_recovery(monkeypatch):
    """Regressions from Dec 22 19:00 run: flat 4-int media_bboxes + mid-run 503 reload recovery."""
    from PIL import Image

    from assistant.visual.subtasks import parse_extract_post
    from assistant.visual.vlm_client import VlmClient

    # 1. Flat 4-int media_bboxes is normalized to [[x1, y1, x2, y2]]
    parsed, ok = parse_extract_post(
        '{"is_ad": false, "author": "r/test", "title": "Hi", "body_text": "", '
        '"media_bboxes": [10, 120, 950, 880]}'
    )
    assert ok and parsed is not None
    assert parsed["media_bboxes"] == [[10, 120, 950, 880]]

    # Nested 2D media_bboxes still works unchanged
    parsed2, ok2 = parse_extract_post(
        '{"is_ad": false, "author": "r/test", "title": "Hi", "body_text": "", '
        '"media_bboxes": [[10, 120, 450, 880], [460, 120, 950, 880]]}'
    )
    assert ok2 and parsed2 is not None
    assert parsed2["media_bboxes"] == [[10, 120, 450, 880], [460, 120, 950, 880]]

    # 2. VlmClient.generate recovers once on 503 when desk unloaded our model mid-run
    client = VlmClient("http://127.0.0.1:19999")
    client._last_model_key = "qwen3_vl_4b"
    reloaded: list[str] = []
    sent_payloads: list[dict[str, Any]] = []

    async def fake_status():
        return {"model": {"state": "unloaded", "model_key": None}}

    async def fake_load_model(model_key: str, wait: bool = True):
        reloaded.append(model_key)
        client._last_model_key = model_key
        return {"state": "loaded", "model_key": model_key}

    class _FakeResp:
        def __init__(self, code: int, body: dict[str, Any]) -> None:
            self.status_code = code
            self._body = body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict[str, Any]:
            return self._body

    class _FakeAsyncClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            sent_payloads.append(dict(json or {}))
            if len(sent_payloads) == 1:
                return _FakeResp(503, {"detail": "Model not loaded"})
            return _FakeResp(200, {"status": "success", "text": '{"ok": true}'})

    monkeypatch.setattr(client, "status", fake_status)
    monkeypatch.setattr(client, "load_model", fake_load_model)
    monkeypatch.setattr(
        "assistant.visual.vlm_client.httpx.AsyncClient", _FakeAsyncClient
    )

    img = Image.new("RGB", (64, 64), (10, 20, 30))
    res = await client.generate(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        [img],
        checkpoint_id="stale_ckpt_1",
    )
    assert res["status"] == "success"
    assert reloaded == ["qwen3_vl_4b"]
    assert len(sent_payloads) == 2
    assert sent_payloads[0].get("checkpoint_id") == "stale_ckpt_1"
    assert "checkpoint_id" not in sent_payloads[1]

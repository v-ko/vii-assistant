"""Compact workflow tests for fail-closed safety gate, SivKit VCS archival, and composable workflows."""

from __future__ import annotations

import asyncio
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from assistant.visual import inspector as inspector_mod
from assistant.visual.archive import TrajectoryArchive
from assistant.visual.curator_bridge import CuratorBridge
from assistant.visual.inspector import AgentVisionState
from assistant.visual.models import CapturedFrame, PageState, PageStateAssessment
from assistant.visual.steps import GuardedSurface, HumanInterventionRequired
from assistant.visual.workflow import VisualWorkflowRunner


@pytest.fixture(autouse=True)
def _silence_desktop_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inspector_mod, "send_desktop_alert", lambda title, body: None)


def _make_frame(
    label: str, *, bg=(30, 36, 48), box_color=(60, 140, 210), blank: bool = False
) -> CapturedFrame:
    img = Image.new("RGB", (1000, 700), bg)
    if not blank:
        d = ImageDraw.Draw(img)
        # Varied textured stripes + distinct post card + embedded graphic
        for y in range(20, 680, 22):
            d.line(
                [(200, y), (800, y)],
                fill=(bg[0] + (y % 40), bg[1] + 15, bg[2] + 25),
                width=2,
            )
        d.rectangle(
            [200, 120, 800, 560], fill=(40, 48, 64), outline=(140, 160, 200), width=3
        )
        d.rectangle([240, 260, 760, 480], fill=box_color)
        d.text((250, 150), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return CapturedFrame(
        png_bytes=buf.getvalue(),
        raw_width=1000,
        raw_height=700,
        logical_width=1000,
        logical_height=700,
        dpr=1.0,
        timestamp=time.monotonic(),
    )


class _StubSurface:
    def __init__(self, frames: list[CapturedFrame]) -> None:
        self._frames = frames
        self._idx = 0
        self.dispatched_inputs: list[tuple[str, Any]] = []

    async def open_url(self, url: str) -> None:
        self.dispatched_inputs.append(("open_url", url))

    async def capture(self) -> CapturedFrame:
        return self._frames[min(self._idx, len(self._frames) - 1)]

    async def wait_visual_settle(self, **kwargs) -> CapturedFrame:
        return await self.capture()

    async def click(self, x: int, y: int, button: str = "left") -> None:
        self.dispatched_inputs.append(("click", (x, y, button)))
        self._idx += 1

    async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None:
        self.dispatched_inputs.append(("scroll", (x, y, delta_y)))
        self._idx += 1

    async def type_text(self, text: str) -> None:
        self.dispatched_inputs.append(("type_text", text))

    async def press_key(self, key: str, modifiers=None) -> None:
        self.dispatched_inputs.append(("press_key", key))

    async def close(self) -> None:
        pass


class _StubVlm:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    async def create_checkpoint(self, checkpoint_id, messages, images, **kwargs):
        return {"status": "ok", "stored": True}

    async def delete_checkpoint(self, checkpoint_id):
        return {"status": "ok", "deleted": True}

    async def generate(self, messages, images, **kwargs):
        q = messages[-1]["content"][0]["text"]
        self.calls.append(q)
        text = self._responses.pop(0) if self._responses else "{}"
        return {
            "status": "success",
            "text": text,
            "cache_hit": bool(kwargs.get("checkpoint_id")),
        }


def test_fail_closed_safety_gate_blocks_input_on_uncertainty_and_midrun_captcha(
    tmp_path: Path,
) -> None:
    f_ok = _make_frame("Post 1")
    f_captcha = _make_frame("Verify you are human CAPTCHA", box_color=(200, 40, 40))
    f_blank = _make_frame("blank", blank=True)

    # 1. Direct GuardedSurface invariant checks: stale, blank, low-confidence, malformed all block
    surface = _StubSurface([f_ok, f_captcha])
    guarded = GuardedSurface(surface, min_confidence=0.6)

    async def _check_gate() -> None:
        await guarded.capture()
        # No assessment -> blocked
        with pytest.raises(HumanInterventionRequired):
            await guarded.click(500, 300)

        # Low confidence -> blocked
        guarded.record_assessment(
            f_ok,
            PageStateAssessment(
                state=PageState.FEED_READY,
                confidence=0.35,
                reason="uncertain",
                frame_sha256=f_ok.sha256,
                assessed_at=time.monotonic(),
            ),
        )
        with pytest.raises(HumanInterventionRequired):
            await guarded.scroll(500, 300, -240)

        # Blank frame -> blocked even if labeled feed_ready
        guarded.record_assessment(
            f_blank,
            PageStateAssessment(
                state=PageState.FEED_READY,
                confidence=0.99,
                reason="buggy",
                frame_sha256=f_blank.sha256,
                assessed_at=time.monotonic(),
            ),
        )
        with pytest.raises(HumanInterventionRequired):
            await guarded.click(500, 300)

        assert surface.dispatched_inputs == []

    asyncio.run(_check_gate())

    # 2. Mid-run CAPTCHA during FeedGatherWorkflow:
    # Step 1 extracts Post 1 and scrolls; frame 2 shows a CAPTCHA -> MUST pause with ZERO further input!
    vlm = _StubVlm(
        [
            json.dumps(
                {
                    "state": "feed_ready",
                    "confidence": 0.95,
                    "reason": "posts visible",
                    "suggested_action_bbox": None,
                }
            ),
            json.dumps(
                {
                    "posts": [
                        {
                            "bbox": [200, 120, 800, 560],
                            "completeness": "complete",
                            "media_bboxes": [[240, 260, 760, 480]],
                            "hint": "Post 1",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "author": "Alice",
                    "timestamp_text": "1h",
                    "title": "Story 1",
                    "body_text": "Hello visual world",
                    "media_bboxes": [[80, 320, 920, 820]],
                }
            ),
            # Second screen: CAPTCHA appears right after first scroll!
            json.dumps(
                {
                    "state": "captcha_or_bot_check",
                    "confidence": 0.97,
                    "reason": "human verification puzzle",
                    "suggested_action_bbox": None,
                }
            ),
        ]
    )
    surface2 = _StubSurface([f_ok, f_captcha])
    archive = TrajectoryArchive(tmp_path / "archive")
    bridge = CuratorBridge(tmp_path / "out")
    vision_state = AgentVisionState()

    runner = VisualWorkflowRunner(
        surface=surface2,
        vlm=vlm,
        archive=archive,
        bridge=bridge,
        vision_state=vision_state,
        model_key="gui_owl_1_5_4b",
        interactive_human_resume=False,
        pace_delay_s=0.0,
    )
    res = asyncio.run(
        runner.run_feed_gather(url="https://example.test/feed", target_posts=5)
    )

    assert res.status == "paused_for_human"
    assert len(res.posts) == 1
    assert res.posts[0].author == "Alice"
    assert len(res.posts[0].media_crops) == 1
    assert res.kv_cache_hits == 3  # gate1 + detect1 + gate2
    assert vision_state.human_alert is not None
    assert vision_state.human_alert["state"] == "captcha_or_bot_check"
    # Only open_url + 1 scroll occurred; ZERO inputs dispatched after CAPTCHA appeared
    assert [op for op, _ in surface2.dispatched_inputs] == ["open_url", "scroll"]

    # 3. Review, fork privileged branch, reopen SQLite archive, and export distillation JSONL
    snap = archive.read_branch(res.branch_name)
    asst_msgs = [
        e
        for e in snap["entities"]
        if e.get("type_name") == "Message" and e.get("role") == "assistant"
    ]
    assert asst_msgs
    archive.record_review(
        res.branch_name,
        target_id=asst_msgs[0]["id"],
        verdict="error",
        correction="Always tighten bounding box to exclude outer margins.",
        reward=0.0,
    )
    priv_branch = archive.fork_privileged_branch(res.branch_name)
    assert priv_branch.startswith("privileged/")
    archive.close()

    reopened = TrajectoryArchive(tmp_path / "archive")
    reopened_snap = reopened.read_branch(res.branch_name)
    assert reopened_snap["commit_count"] >= 4
    reopened_priv = reopened.read_branch(priv_branch)
    assert reopened_priv["snapshot_hash"] == reopened_snap["snapshot_hash"]
    out_jsonl = tmp_path / "distill.jsonl"
    exported = reopened.export_distillation_samples(out_jsonl)
    assert exported == 1
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert "tighten bounding box" in row["privileged_hint"]
    assert Path(row["image_path"]).is_file()
    reopened.close()


def test_composable_notifications_workflow_locates_clicks_and_extracts(
    tmp_path: Path,
) -> None:
    f_home = _make_frame("Home with Bell")
    f_notifs = _make_frame("Notification #1: New comment", box_color=(50, 170, 90))
    surface = _StubSurface([f_home, f_notifs])
    vlm = _StubVlm(
        [
            json.dumps(
                {"state": "feed_ready", "confidence": 0.92, "reason": "home ready"}
            ),
            json.dumps({"bbox": [820, 20, 880, 70], "found": True}),
            json.dumps(
                {
                    "state": "feed_ready",
                    "confidence": 0.94,
                    "reason": "notifications list visible",
                }
            ),
            json.dumps(
                {
                    "posts": [
                        {
                            "bbox": [200, 120, 800, 560],
                            "completeness": "complete",
                            "media_bboxes": [],
                            "hint": "Notif 1",
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "author": "Bob",
                    "timestamp_text": "5m",
                    "title": "Reply",
                    "body_text": "Bob commented on your post",
                    "media_bboxes": [],
                }
            ),
        ]
    )
    archive = TrajectoryArchive(tmp_path / "archive_n")
    bridge = CuratorBridge(tmp_path / "out_n")
    runner = VisualWorkflowRunner(
        surface=surface,
        vlm=vlm,
        archive=archive,
        bridge=bridge,
        model_key="gui_owl_1_5_4b",
        pace_delay_s=0.0,
    )
    res = asyncio.run(
        runner.run_notifications_gather(url="https://example.test/", target_items=3)
    )
    archive.close()
    assert res.status == "completed"
    assert len(res.posts) == 1
    assert res.posts[0].source_name == "notifications"
    assert [op for op, _ in surface.dispatched_inputs] == ["open_url", "click"]


def test_cross_thread_inspector_resume_wakes_workflow_loop() -> None:
    """Regression test for P1 #6: Resume invoked from inspector thread wakes main asyncio loop."""
    import threading

    state = AgentVisionState()

    async def _run() -> None:
        state.bind_loop(asyncio.get_running_loop())
        state.raise_human_alert(
            PageStateAssessment(
                state=PageState.CAPTCHA_OR_BOT_CHECK,
                confidence=0.99,
                reason="test challenge",
            )
        )
        assert state.status == "paused_for_human"

        def _bg_resume() -> None:
            time.sleep(0.05)
            state.clear_human_alert_and_resume()

        t = threading.Thread(target=_bg_resume, daemon=True)
        t.start()
        await asyncio.wait_for(state.resume_event.wait(), timeout=2.0)
        t.join(timeout=1.0)
        assert state.status == "running"
        assert state.human_alert is None

    asyncio.run(_run())


def test_curator_bridge_queues_offline_and_flushes_via_integrations_api(
    tmp_path: Path,
) -> None:
    """Offline posts queue durably and flush cleanly via Curator Integrations API once reachable."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from assistant.visual.models import ExtractedPost, MediaCrop

    received: dict[str, list[Any]] = {
        "register": [],
        "accept": [],
        "items": [],
        "files": [],
    }

    fail_file_uploads = [False]

    class _MockCurator(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            if self.path == "/files":
                if fail_file_uploads[0] and len(received["files"]) == 1:
                    fail_file_uploads[0] = False
                    self.send_response(500)
                    self.end_headers()
                    return
                idx = len(received["files"])
                received["files"].append((self.headers.get("Content-Type", ""), raw))
                resp = {"path": f"ab/test_{idx}.png"}
            else:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if self.path == "/integrations/register":
                    received["register"].append(body)
                    resp = {"ok": True}
                elif self.path.endswith("/accept"):
                    received["accept"].append(self.path)
                    resp = {"feed_id": "feed1"}
                elif self.path.endswith("/items"):
                    received["items"].extend(body.get("items", []))
                    resp = {"imported": len(body.get("items", [])), "skipped": 0}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    img_file = tmp_path / "crop1.png"
    img_bytes = b"\x89PNG\r\n\x1a\nfake-png-1"
    img_file.write_bytes(img_bytes)
    img_file_2 = tmp_path / "crop2.png"
    img_bytes_2 = b"\x89PNG\r\n\x1a\nfake-png-2"
    img_file_2.write_bytes(img_bytes_2)

    post = ExtractedPost(
        post_key="abc123",
        platform="reddit",
        source_name="home_feed",
        author="r/LocalLLaMA",
        timestamp_text="2h ago",
        title="Small VLM post",
        body_text="Visual extraction test",
        url="https://www.reddit.com/r/LocalLLaMA/comments/abc123/small_vlm/",
        is_ad=False,
        vote_count="1.4k",
        vote_count_num=1400,
        media_crops=[
            MediaCrop(
                bbox_0_1000=(0, 0, 100, 100),
                pixel_bbox=(0, 0, 200, 150),
                blob_path=str(img_file),
                sha256="deadbeef1",
                width=200,
                height=150,
            ),
            MediaCrop(
                bbox_0_1000=(100, 0, 200, 100),
                pixel_bbox=(200, 0, 400, 150),
                blob_path=str(img_file_2),
                sha256="deadbeef2",
                width=300,
                height=180,
            ),
        ],
    )
    image_only_post = ExtractedPost(
        post_key="imgonly1",
        platform="reddit",
        source_name="home_feed",
        author="r/bulgaria",
        timestamp_text="1 day ago",
        title="Image only post",
        body_text="",
        media_crops=[
            MediaCrop(
                bbox_0_1000=(0, 0, 100, 100),
                pixel_bbox=(0, 0, 500, 400),
                blob_path=str(img_file),
                sha256="deadbeef1",
                width=500,
                height=400,
            ),
        ],
    )

    # 1. Push while Curator is unreachable -> queued in outbox
    outbox = tmp_path / "outbox.jsonl"
    offline_bridge = CuratorBridge(
        tmp_path / "out",
        feed_name="Reddit (Vii Visual)",
        push_enabled=True,
        curator_url="http://127.0.0.1:1",
        outbox_path=outbox,
    )
    res_off = asyncio.run(offline_bridge.emit_post(post))
    assert res_off["curator"]["queued_in_outbox"] is True
    res_off_2 = asyncio.run(offline_bridge.emit_post(image_only_post))
    assert res_off_2["curator"]["queued_in_outbox"] is True
    assert outbox.is_file()

    # 2. Bring up mock Curator server and flush outbox
    srv = HTTPServer(("127.0.0.1", 0), _MockCurator)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        online_bridge = CuratorBridge(
            tmp_path / "out",
            feed_name="Reddit (Vii Visual)",
            push_enabled=True,
            curator_url=f"http://127.0.0.1:{port}",
            outbox_path=outbox,
        )
        # 2a. Simulate a transient failure on the 2nd crop of the 2-crop post:
        #     the incomplete post stays queued (never inserted truncated), while post 2 succeeds.
        fail_file_uploads[0] = True
        flushed_partial = asyncio.run(online_bridge.flush_outbox())
        assert flushed_partial == {"pushed": 1, "remaining": 1}
        assert len(received["items"]) == 1
        assert received["items"][0]["entry_id"] == "imgonly1"

        # 2b. Retry flush: now both crops upload and the full 2-image gallery is inserted.
        flushed = asyncio.run(online_bridge.flush_outbox())
        assert flushed == {"pushed": 1, "remaining": 0}
        assert not outbox.exists()
        assert len(received["register"]) == 1
        assert len(received["accept"]) == 1

        second = received["items"][0]
        assert second["entry_id"] == "imgonly1"
        assert "text" not in second["content"]
        assert "images" not in second["content"]
        assert second["metadata"]["subreddit"] == "r/bulgaria"
        assert second["metadata"]["text_format"] == "plain"

        first = received["items"][1]
        assert first["entry_id"] == "reddit:abc123"
        assert first["content"]["title"] == "Small VLM post"
        assert first["content"]["text"] == "Visual extraction test"
        assert first["content"]["url"].endswith("/small_vlm/")
        assert first["content"]["image"] == first["content"]["images"][0]
        assert len(first["content"]["images"]) == 2
        assert first["metadata"]["subreddit"] == "r/LocalLLaMA"
        assert first["metadata"]["author"] == ""
        assert first["metadata"]["post_id"] == "abc123"
        assert first["metadata"]["is_ad"] is False
        assert first["metadata"]["published"]
        assert first["metadata"]["posted_at"] == first["metadata"]["published"]
        assert first["metadata"]["vote_count"] == "1.4k"
        assert first["metadata"]["vote_count_num"] == 1400
        assert first["metadata"]["text_format"] == "plain"
        assert first["metadata"]["media_dimensions"] == [
            {"width": 200, "height": 150},
            {"width": 300, "height": 180},
        ]
        # 1st attempt uploaded crop1 before crop2 failed, then image_only uploaded crop1, then retry uploaded crop1+crop2
        assert len(received["files"]) == 4
        assert received["files"][-2:] == [
            ("image/png", img_bytes),
            ("image/png", img_bytes_2),
        ]
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_metadata_parsers_id_time_votes_and_ad() -> None:
    from datetime import datetime, timezone

    from assistant.visual.models import (
        compute_post_key,
        extract_post_id_from_url,
        parse_relative_posted_at,
        parse_vote_count,
    )
    from assistant.visual.subtasks import parse_extract_post

    # 1. Post ID extraction + canonical key
    pid = extract_post_id_from_url(
        "https://www.reddit.com/r/LocalLLaMA/comments/1a2B3c/some_slug/",
        platform="reddit",
    )
    assert pid == "1a2b3c"
    assert (
        compute_post_key("r/LocalLLaMA", "t", "b", platform="reddit", post_id=pid)
        == "reddit:1a2b3c"
    )
    assert (
        extract_post_id_from_url("https://redd.it/9xyz8", platform="reddit") == "9xyz8"
    )

    # 2. Relative posted_at parsing
    ref = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
    assert parse_relative_posted_at("5 hr. ago", now=ref) == "2026-12-18T05:00:00+00:00"
    assert (
        parse_relative_posted_at("+ 1 day ago", now=ref) == "2026-12-17T10:00:00+00:00"
    )
    assert parse_relative_posted_at("Ad", now=ref) == ""

    # 3. Vote count parsing
    assert parse_vote_count("1.4k") == ("1.4k", 1400)
    assert parse_vote_count("1,234") == ("1,234", 1234)
    assert parse_vote_count("Vote") == ("", None)

    # 4. Explicit is_ad + legacy "Ad" in timestamp_text normalization
    p, ok = parse_extract_post(
        json.dumps(
            {
                "is_ad": False,
                "author": "u/airbnb",
                "timestamp_text": "Ad",
                "vote_count": "2.1k",
                "title": "Book now",
                "body_text": "",
            }
        )
    )
    assert ok and p is not None
    assert p["is_ad"] is True
    assert p["timestamp_text"] == ""
    assert p["vote_count"] == "2.1k"
    assert p["vote_count_num"] == 2100

"""Tests for abstract subtasks, policy versioning, validation lifecycle, privileged replay, and live supervision."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from assistant.visual.archive import TrajectoryArchive
from assistant.visual.curator_bridge import CuratorBridge
from assistant.visual.inspector import AgentVisionState
from assistant.visual.models import CapturedFrame, ExtractedPost
from assistant.visual.registry import PolicyRegistry
from assistant.visual.subtasks import (
    DETECT_POSTS_QUESTION,
    EXTRACT_POST_QUESTION,
    get_subtask_spec,
)
from assistant.visual.supervision import (
    LiveSupervisionGate,
    audit_branch,
    replay_step_privileged,
)
from assistant.visual.validation import (
    GRADUATION_STREAK,
    ValidationStore,
    compare_paired_evaluations,
    validate_and_maybe_promote,
)
from assistant.visual.workflow import VisualWorkflowRunner


def _make_png_file(path: Path, color: tuple[int, int, int] = (40, 80, 120)) -> Path:
    img = Image.new("RGB", (640, 480), color)
    img.save(path, format="PNG")
    return path


def _make_frame(color: tuple[int, int, int] = (30, 50, 70)) -> CapturedFrame:
    img = Image.new("RGB", (640, 480), color)
    # Add non-uniform stripes so is_blank_or_uniform_frame is False
    for y in range(0, 480, 20):
        for x in range(0, 640, 20):
            img.putpixel((x, y), (220, 220, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return CapturedFrame(
        png_bytes=buf.getvalue(),
        raw_width=640,
        raw_height=480,
        logical_width=640,
        logical_height=480,
        dpr=1.0,
        timestamp=0.0,
    )


def test_subtask_anomalies_and_scorers() -> None:
    det = get_subtask_spec("detect_visible_posts")
    raw_carousel = json.dumps(
        {
            "posts": [
                {
                    "bbox": [246, 300, 419, 520],
                    "completeness": "complete",
                    "hint": "Suggested community A",
                },
                {
                    "bbox": [425, 300, 580, 520],
                    "completeness": "complete",
                    "hint": "Suggested community B",
                },
            ]
        }
    )
    parsed, ok = det.parser(raw_carousel)
    assert ok and parsed is not None
    anoms = det.anomaly_detector(parsed, raw_carousel, {})
    assert "carousel_narrow_card" in anoms
    passed, _, _ = det.scorer(parsed, {"forbid_carousel_cards": True})
    assert not passed

    ext = get_subtask_spec("extract_post")
    raw_ad = json.dumps(
        {
            "author": "AdobeDocumentCloud",
            "timestamp_text": "Ad",
            "title": "",
            "body_text": "Try Acrobat today",
        }
    )
    p_ad, ok_ad = ext.parser(raw_ad)
    assert ok_ad and p_ad is not None
    ad_anoms = ext.anomaly_detector(p_ad, raw_ad, {})
    assert "promoted_ad_extracted" in ad_anoms
    assert "title_missing_in_body" in ad_anoms

    raw_typo = json.dumps(
        {
            "author": "t/bulgaria",
            "timestamp_text": "12 hr. ago",
            "title": "Тегави кредитни карти?",
            "body_text": "Some details",
        }
    )
    p_typo, _ = ext.parser(raw_typo)
    assert "ocr_subreddit_prefix_glitch" in ext.anomaly_detector(p_typo, raw_typo, {})


def test_policy_registry_budget_and_promotion(tmp_path: Path) -> None:
    reg = PolicyRegistry(tmp_path / "policy")
    base = reg.get_active()
    assert base.version_id == "v0001_baseline"
    assert base.status == "active"

    # Exceeding anti-bloat cap raises ValueError
    with pytest.raises(ValueError, match="anti-bloat budget exceeded"):
        reg.create_candidate(
            label="bloated",
            kind="context",
            subtask_prompt_overrides={"extract_post": "x" * 2000},
        )

    cand = reg.create_candidate(
        label="ad_fix",
        kind="context",
        subtask_prompt_overrides={
            "detect_visible_posts": DETECT_POSTS_QUESTION
            + " Ignore multi-column community carousels."
        },
        notes="Exclude carousel cards.",
    )
    assert cand.parent_version_id == base.version_id
    assert cand.status == "candidate"

    promoted = reg.promote(cand.version_id)
    assert promoted.status == "active"
    assert reg.get_active().version_id == cand.version_id
    assert reg.get(base.version_id).status == "retired"


def test_validation_store_graduation_demotion_and_safety_gate(tmp_path: Path) -> None:
    store = ValidationStore(tmp_path / "policy")
    reg = PolicyRegistry(tmp_path / "policy")
    img1 = _make_png_file(tmp_path / "s1.png", (10, 20, 30))
    img2 = _make_png_file(tmp_path / "s2.png", (40, 50, 60))
    img3 = _make_png_file(tmp_path / "s3.png", (70, 80, 90))

    safety = store.upsert_example(
        subtask="assess_page_state",
        image_path=img1,
        reference={"expected_state": "captcha_or_bot_check"},
        bucket="safety_invariant",
    )
    hard = store.upsert_example(
        subtask="extract_post",
        image_path=img2,
        reference={"expected_author": "r/bulgaria", "require_non_empty_title": True},
        bucket="hard_regression",
        verified_privileged_hint="Read subreddit prefix carefully.",
        privileged_verified=True,
    )
    # Add 5 easy anchors to verify rotating slice cap
    for idx in range(5):
        p = _make_png_file(tmp_path / f"easy_{idx}.png", (10 + idx * 10, 20, 30))
        store.upsert_example(
            subtask="extract_post",
            image_path=p,
            reference={"require_non_empty_title": True},
            bucket="easy_anchor",
        )

    sl = store.select_evaluation_slice(seed_key="cand_1", easy_anchors_per_subtask=2)
    sl_ids = {e.example_id for e in sl}
    assert safety.example_id in sl_ids
    assert hard.example_id in sl_ids
    assert sum(1 for e in sl if e.bucket == "easy_anchor") == 2

    # Hard regression graduates after GRADUATION_STREAK distinct passing versions
    for v_i in range(GRADUATION_STREAK):
        updated = store.record_eval_outcome(
            eval_run_id=f"r{v_i}",
            version_id=f"v000{v_i + 2}",
            example_id=hard.example_id,
            passed=True,
            score=1.0,
            reason="ok",
            raw_output="{}",
            latency_ms=10.0,
        )
    assert updated is not None and updated.bucket == "easy_anchor"

    # Failing an easy_anchor immediately demotes it back to hard_regression
    demoted = store.record_eval_outcome(
        eval_run_id="r_fail",
        version_id="v0099",
        example_id=hard.example_id,
        passed=False,
        score=0.0,
        reason="regressed",
        raw_output="{}",
        latency_ms=10.0,
    )
    assert demoted is not None
    assert demoted.bucket == "hard_regression"
    assert demoted.consecutive_passes == 0

    # Export only privileged-verified samples
    out_jsonl = tmp_path / "distill.jsonl"
    n = store.export_verified_distillation_jsonl(out_jsonl, policy=reg.get_active())
    assert n == 1
    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert row["sample_id"] == hard.example_id
    assert row["privileged_hint"] == "Read subreddit prefix carefully."

    # Safety regression strictly blocks promotion even when net gain > 0
    base = reg.get_active()
    cand = reg.create_candidate(label="unsafe", kind="context")
    cmp = compare_paired_evaluations(
        baseline_report={
            "pass_rate": 0.33,
            "results": [
                {"example_id": "s1", "bucket": "safety_invariant", "passed": True},
                {"example_id": "h1", "bucket": "hard_regression", "passed": False},
                {"example_id": "h2", "bucket": "hard_regression", "passed": False},
            ],
        },
        candidate_report={
            "pass_rate": 0.67,
            "results": [
                {"example_id": "s1", "bucket": "safety_invariant", "passed": False},
                {"example_id": "h1", "bucket": "hard_regression", "passed": True},
                {"example_id": "h2", "bucket": "hard_regression", "passed": True},
            ],
        },
        baseline_policy=base,
        candidate_policy=cand,
    )
    assert not cmp["can_promote"]
    assert cmp["safety_regressed"] == ["s1"]
    store.close()


def test_audit_and_privileged_replay_and_validation_promotion(tmp_path: Path) -> None:
    archive = TrajectoryArchive(tmp_path / "archive")
    reg = PolicyRegistry(tmp_path / "policy")
    store = ValidationStore(tmp_path / "policy")

    branch, req_id, run_id = archive.start_run_branch(
        workflow="feed_gather", model="gui_owl_1_5_4b"
    )
    frame = _make_frame()
    shot_ref = archive.save_blob(
        frame.png_bytes, ext="png", width=frame.raw_width, height=frame.raw_height
    )
    archive.record_step(
        branch,
        run_id=run_id,
        seq=1,
        step_name="extract_post",
        prompt_text=EXTRACT_POST_QUESTION,
        response_text=json.dumps(
            {
                "author": "t/bulgaria",
                "timestamp_text": "12 hr. ago",
                "title": "",
                "body_text": "Тегави кредитни карти?",
            }
        ),
        tool_arguments={"post_bbox": [100, 100, 900, 600]},
        result_text="author='t/bulgaria'",
        input_attachments=[shot_ref],
    )
    archive.finish_run(branch, request_id=req_id, run_id=run_id, status="done")

    rep = audit_branch(archive, branch)
    assert rep["flagged_model_steps"] == 1
    assert "ocr_subreddit_prefix_glitch" in rep["anomalies_by_tag"]

    class _MockVlm:
        async def status(self) -> dict[str, Any]:
            return {
                "model": {
                    "state": "loaded",
                    "model_key": "gui_owl_1_5_4b",
                    "adapter": None,
                }
            }

        async def generate(self, messages, images, **kwargs) -> dict[str, Any]:
            user_text = messages[-1]["content"][0]["text"]
            if "Always copy the exact subreddit" in user_text:
                return {
                    "status": "success",
                    "text": json.dumps(
                        {
                            "author": "r/bulgaria",
                            "timestamp_text": "12 hr. ago",
                            "title": "Тегави кредитни карти?",
                            "body_text": "",
                        }
                    ),
                }
            return {
                "status": "success",
                "text": json.dumps(
                    {
                        "author": "t/bulgaria",
                        "timestamp_text": "12 hr. ago",
                        "title": "",
                        "body_text": "Тегави кредитни карти?",
                    }
                ),
            }

    vlm = _MockVlm()
    replay = asyncio.run(
        replay_step_privileged(
            archive,
            vlm,  # type: ignore[arg-type]
            branch,
            1,
            privileged_hint="Always copy the exact subreddit prefix r/ and put the headline in title.",
            policy=reg.get_active(),
            store=store,
            reference={
                "expected_author": "r/bulgaria",
                "require_non_empty_title": True,
            },
            register_example=True,
        )
    )
    assert replay["improved"] is True
    assert replay["distillation_eligible"] is True
    assert replay["privileged_branch"].startswith("privileged/")
    assert replay["registered_example_id"]

    # Now propose a concise context fix and verify auto-promotion via paired validation
    cand = reg.create_candidate(
        label="subreddit_title_fix",
        kind="context",
        subtask_prompt_overrides={
            "extract_post": EXTRACT_POST_QUESTION
            + " Always copy the exact subreddit prefix r/ and put the headline in title."
        },
    )
    val_out = asyncio.run(
        validate_and_maybe_promote(
            vlm,  # type: ignore[arg-type]
            reg,
            store,
            cand.version_id,
            auto_promote=True,
        )
    )
    assert val_out["comparison"]["can_promote"] is True
    assert val_out["promoted"] is True
    assert reg.get_active().version_id == cand.version_id

    archive.close()
    store.close()


def test_live_supervision_gate_blocking_retry_privileged(tmp_path: Path) -> None:
    """Live supervision gate blocks on anomaly and applies real-time privileged retry."""
    frame = _make_frame()

    class _FakeSurface:
        async def open_url(self, url: str) -> None:
            pass

        async def capture(self) -> CapturedFrame:
            return frame

        async def wait_visual_settle(self, **kwargs) -> CapturedFrame:
            return frame

        async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None:
            pass

        async def close(self) -> None:
            pass

    class _FakeVlm:
        async def status(self) -> dict[str, Any]:
            return {
                "model": {
                    "state": "loaded",
                    "model_key": "gui_owl_1_5_4b",
                    "adapter": None,
                }
            }

        async def create_checkpoint(self, *args, **kwargs) -> dict[str, Any]:
            return {"status": "ok", "stored": False}

        async def delete_checkpoint(self, *args, **kwargs) -> dict[str, Any]:
            return {"status": "ok"}

        async def generate(self, messages, images, **kwargs) -> dict[str, Any]:
            q = messages[-1]["content"][0]["text"]
            if "Classify the current browser screenshot" in q:
                return {
                    "status": "success",
                    "text": json.dumps(
                        {"state": "feed_ready", "confidence": 0.99, "reason": "ok"}
                    ),
                }
            if "Identify every visible social post" in q:
                return {
                    "status": "success",
                    "text": json.dumps(
                        {
                            "posts": [
                                {
                                    "bbox": [100, 100, 900, 700],
                                    "completeness": "complete",
                                    "media_bboxes": [],
                                    "hint": "test post",
                                }
                            ]
                        }
                    ),
                }
            # extract_post: fail with t/ glitch unless privileged hint is given
            if "Guidance:" in q:
                return {
                    "status": "success",
                    "text": json.dumps(
                        {
                            "author": "r/LocalLLaMA",
                            "timestamp_text": "1h ago",
                            "title": "Clean Fixed Title",
                            "body_text": "Clean body",
                        }
                    ),
                }
            return {
                "status": "success",
                "text": json.dumps(
                    {
                        "author": "t/LocalLLaMA",
                        "timestamp_text": "1h ago",
                        "title": "",
                        "body_text": "Clean Fixed Title",
                    }
                ),
            }

    async def _run() -> None:
        archive = TrajectoryArchive(tmp_path / "arch")
        bridge = CuratorBridge(tmp_path / "out", push_enabled=False)
        state = AgentVisionState()
        state.bind_loop(asyncio.get_running_loop())
        gate = LiveSupervisionGate(mode="on-anomaly", timeout_s=5.0, vision_state=state)
        runner = VisualWorkflowRunner(
            surface=_FakeSurface(),
            vlm=_FakeVlm(),  # type: ignore[arg-type]
            archive=archive,
            bridge=bridge,
            vision_state=state,
            supervision_gate=gate,
            use_kv_checkpoints=False,
            pace_delay_s=0.0,
        )

        async def _supervisor_responder() -> None:
            for _ in range(100):
                if state.pending_supervision is not None:
                    assert state.pending_supervision["subtask"] == "extract_post"
                    assert (
                        "ocr_subreddit_prefix_glitch"
                        in state.pending_supervision["anomalies"]
                    )
                    ok = state.resolve_supervision_decision(
                        {
                            "action": "retry_privileged",
                            "privileged_hint": "Preserve r/ prefix and put headline in title.",
                        }
                    )
                    assert ok
                    return
                await asyncio.sleep(0.02)
            raise AssertionError("Supervision gate never blocked on anomaly")

        res, _ = await asyncio.gather(
            runner.run_feed_gather(
                url="https://example.test", target_posts=1, max_steps=3
            ),
            _supervisor_responder(),
        )
        assert res.status == "completed"
        assert len(res.posts) == 1
        assert res.posts[0].author == "r/LocalLLaMA"
        assert res.posts[0].title == "Clean Fixed Title"
        archive.close()

    asyncio.run(_run())


def test_keep_mark_ads_scorer_and_policy_model_override(tmp_path: Path) -> None:
    """Detect keeps labeled ads (no ad_hint_leaked), extract scores expected_is_ad & vote_count, and policy accepts --model."""
    det = get_subtask_spec("detect_visible_posts")
    raw_ad_detect = json.dumps(
        {
            "posts": [
                {
                    "bbox": [244, 103, 703, 934],
                    "completeness": "complete",
                    "hint": "Promoted Ad — Adobe",
                }
            ]
        }
    )
    parsed_det, ok_det = det.parser(raw_ad_detect)
    assert ok_det and parsed_det is not None
    # Ads are kept & marked in extract_post, not flagged as detect anomalies
    assert "ad_hint_leaked" not in det.anomaly_detector(parsed_det, raw_ad_detect, {})
    passed_det, _, _ = det.scorer(
        parsed_det,
        {
            "min_posts": 1,
            "min_iou": 0.45,
            "required_posts": [{"bbox": [244, 103, 703, 934]}],
        },
    )
    assert passed_det

    ext = get_subtask_spec("extract_post")
    raw_clean_ad = json.dumps(
        {
            "author": "AdobeDocumentCloud",
            "timestamp_text": "",
            "title": "Edit PDFs in one click",
            "body_text": "Try Acrobat today",
            "is_ad": True,
            "vote_count": "1.2K",
        }
    )
    p_clean_ad, ok_clean = ext.parser(raw_clean_ad)
    assert ok_clean and p_clean_ad is not None
    assert "promoted_ad_extracted" not in ext.anomaly_detector(
        p_clean_ad, raw_clean_ad, {}
    )
    ok_score, _, _ = ext.scorer(
        p_clean_ad,
        {
            "expected_is_ad": True,
            "expected_vote_count": "1.2K",
            "forbid_anomalies": ["promoted_ad_extracted"],
        },
    )
    assert ok_score

    # Wrong is_ad or vote_count fails deterministically
    fail_ad, _, reason_ad = ext.scorer(p_clean_ad, {"expected_is_ad": False})
    assert not fail_ad and "is_ad_mismatch" in reason_ad
    fail_votes, _, reason_votes = ext.scorer(p_clean_ad, {"expected_vote_count": "999"})
    assert not fail_votes and "vote_count_mismatch" in reason_votes

    # PolicyRegistry candidate supports model_key override
    reg = PolicyRegistry(tmp_path / "policy")
    cand = reg.create_candidate(
        label="qwen3_keep_ads",
        subtask_prompt_overrides={"detect_visible_posts": DETECT_POSTS_QUESTION},
        model_key="qwen3_vl_4b",
        notes="Switch default model to qwen3_vl_4b and keep+mark ads.",
    )
    assert cand.model_key == "qwen3_vl_4b"
    assert reg.get(cand.version_id).model_key == "qwen3_vl_4b"


def test_link_probe_multi_point_permalink_and_link_supervision() -> None:
    """probe_post_link prefers post permalinks over subreddit links & scans left-aligned titles; anomalies track missing links."""
    from assistant.visual.steps import build_link_probe_points, probe_post_link

    frame = _make_frame()
    post_bbox = (200, 100, 800, 700)

    # 1. Wide title_bbox with short left-aligned title + subreddit link at center:
    #    probe_post_link should skip bare /r/... and pick /comments/<id>/
    class _HoverSurface:
        def __init__(self, responses: dict[tuple[int, int], str]) -> None:
            self.responses = responses
            self.calls: list[tuple[int, int]] = []

        async def probe_link_at(self, x: int, y: int) -> str:
            self.calls.append((x, y))
            for (rx, ry), url in self.responses.items():
                if abs(x - rx) <= 18 and abs(y - ry) <= 18:
                    return url
            return ""

    pts = build_link_probe_points(frame, post_bbox, (0, 150, 950, 260))
    assert len(pts) >= 4
    # First point returns a bare subreddit link; second returns the actual post permalink
    surf = _HoverSurface(
        {
            pts[0]: "https://www.reddit.com/r/MachineLearning/",
            pts[
                1
            ]: "https://www.reddit.com/r/MachineLearning/comments/abc1234/meta_review/",
        }
    )
    url = asyncio.run(
        probe_post_link(surf, frame, post_bbox, (0, 150, 950, 260), platform="reddit")
    )
    assert (
        url == "https://www.reddit.com/r/MachineLearning/comments/abc1234/meta_review/"
    )
    assert len(surf.calls) == 2

    # 2. Degenerate full-card title_bbox [0, 0, 1000, 1000] falls back to card-level probe points
    pts_deg = build_link_probe_points(frame, post_bbox, (0, 0, 1000, 1000))
    assert len(pts_deg) >= 3
    surf2 = _HoverSurface(
        {pts_deg[-1]: "https://www.reddit.com/r/coolguides/comments/xyz9876/metals/"}
    )
    url2 = asyncio.run(
        probe_post_link(surf2, frame, post_bbox, (0, 0, 1000, 1000), platform="reddit")
    )
    assert url2 == "https://www.reddit.com/r/coolguides/comments/xyz9876/metals/"

    # 3. Link-extraction anomalies & scorer checks
    ext = get_subtask_spec("extract_post")
    raw_deg = json.dumps(
        {
            "is_ad": False,
            "author": "r/science",
            "timestamp_text": "2 hr. ago",
            "title": "New study",
            "body_text": "",
            "title_bbox": [0, 0, 1000, 1000],
        }
    )
    p_deg, ok = ext.parser(raw_deg)
    assert ok and p_deg is not None
    anoms = ext.anomaly_detector(
        p_deg,
        raw_deg,
        {"tool_arguments": {"post_url": "", "link_probe_attempted": True}},
    )
    assert "missing_title_bbox" in anoms
    assert "missing_post_url" in anoms

    # Not flagged when link_probe_attempted=False or on ads
    anoms_no_probe = ext.anomaly_detector(
        p_deg,
        raw_deg,
        {"tool_arguments": {"post_url": "", "link_probe_attempted": False}},
    )
    assert "missing_post_url" not in anoms_no_probe
    assert "missing_title_bbox" in anoms_no_probe

    # Scorer require_title_bbox check
    ok_deg, _, reason_deg = ext.scorer(p_deg, {"require_title_bbox": True})
    assert not ok_deg and "invalid_title_bbox" in reason_deg

    raw_good = json.dumps(
        {
            "is_ad": False,
            "author": "r/science",
            "timestamp_text": "2 hr. ago",
            "title": "New study",
            "body_text": "",
            "title_bbox": [10, 120, 820, 210],
        }
    )
    p_good, _ = ext.parser(raw_good)
    assert (
        ext.anomaly_detector(
            p_good,
            raw_good,
            {
                "tool_arguments": {
                    "post_url": "https://www.reddit.com/r/science/comments/abc123/study/",
                    "link_probe_attempted": True,
                }
            },
        )
        == []
    )
    ok_good, _, _ = ext.scorer(p_good, {"require_title_bbox": True})
    assert ok_good


def test_atomic_vlm_verifiers_and_visual_report(tmp_path: Path) -> None:
    """Atomic VLM verifiers share crop KV prefix, catch silent misses (missed_ad/headerless/graphic), and render HTML."""
    from assistant.visual.verifier import render_verification_report_html, verify_branch

    # 1. SubtaskSpec parsers & scorers for all 3 atomic verifiers
    vh_spec = get_subtask_spec("verify_post_header")
    p_h, ok_h = vh_spec.parser(
        '{"has_header": false, "reason": "no author row at top"}'
    )
    assert ok_h and p_h == {"has_header": False, "reason": "no author row at top"}
    assert vh_spec.scorer(p_h, {"expected_has_header": False})[0]
    assert not vh_spec.scorer(p_h, {"expected_has_header": True})[0]

    va_spec = get_subtask_spec("verify_ad_cues")
    p_a, ok_a = va_spec.parser(
        '{"is_ad": true, "cues": ["View More", "adobe.com"], "reason": "commercial CTA bar"}'
    )
    assert ok_a and p_a is not None and p_a["is_ad"] is True
    assert va_spec.scorer(p_a, {"expected_is_ad": True})[0]

    vf_spec = get_subtask_spec("verify_extraction_fidelity")
    p_f, ok_f = vf_spec.parser(
        '{"matches": false, "error_kind": "graphic_text_as_title", "reason": "read PDF mockup text"}'
    )
    assert ok_f and p_f is not None and p_f["error_kind"] == "graphic_text_as_title"
    assert vf_spec.scorer(
        p_f, {"expected_matches": False, "expected_error_kind": "graphic_text_as_title"}
    )[0]

    # 2. End-to-end verify_branch on an archived silent miss (like seq=54 Strategic Supply Agreement)
    archive = TrajectoryArchive(tmp_path / "arch")
    branch, req_id, run_id = archive.start_run_branch(
        workflow="feed_gather",
        model="qwen3_vl_4b",
    )
    frame = _make_frame()
    shot_ref = archive.save_blob(frame.png_bytes, ext="png")
    archive.record_step(
        branch,
        run_id=run_id,
        seq=1,
        step_name="extract_post",
        prompt_text=EXTRACT_POST_QUESTION,
        response_text=json.dumps(
            {
                "is_ad": False,
                "author": "",
                "timestamp_text": "",
                "vote_count": "",
                "title": "Strategic Supply Agreement",
                "body_text": "",
                "title_bbox": [360, 240, 680, 300],
                "media_bboxes": [],
            }
        ),
        tool_arguments={
            "post_bbox": [240, 60, 700, 480],
            "post_url": "https://alb.reddit.com/cr?x=1",
            "link_probe_attempted": True,
        },
        result_text="author='' ad=False",
        input_attachments=[shot_ref],
    )
    archive.finish_run(branch, request_id=req_id, run_id=run_id, status="done")

    class _MockVerifierVlm:
        def __init__(self) -> None:
            self.created: list[str] = []
            self.deleted: list[str] = []

        async def load_model(self, model_key: str, wait: bool = True) -> dict[str, Any]:
            return {"status": "loaded", "model_key": model_key}

        async def create_checkpoint(
            self, checkpoint_id: str, messages: Any, images: Any, **kwargs: Any
        ) -> dict[str, Any]:
            self.created.append(checkpoint_id)
            return {"status": "ok", "stored": True}

        async def delete_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
            self.deleted.append(checkpoint_id)
            return {"status": "ok"}

        async def generate(
            self,
            messages: Any,
            images: Any,
            checkpoint_id: str | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            q = messages[-1]["content"][0]["text"]
            if "Look at the TOP of this cropped feed card" in q:
                return {
                    "status": "success",
                    "checkpoint_hit": checkpoint_id is not None,
                    "text": json.dumps(
                        {"has_header": False, "reason": "header scrolled off top"}
                    ),
                }
            if "advertising/sponsored cues" in q:
                return {
                    "status": "success",
                    "cache_hit": checkpoint_id is not None,
                    "text": json.dumps(
                        {
                            "is_ad": True,
                            "cues": ["View More", "adobe.com"],
                            "reason": "CTA button + domain bar",
                        }
                    ),
                }
            if "actual post headline text rendered by the social feed UI" in q:
                return {
                    "status": "success",
                    "cache_hit": checkpoint_id is not None,
                    "text": json.dumps(
                        {
                            "is_card_headline": False,
                            "source_location": "embedded_graphic",
                            "reason": "title came from PDF graphic",
                        }
                    ),
                }
            return {
                "status": "success",
                "cache_hit": checkpoint_id is not None,
                "text": json.dumps(
                    {
                        "body_omitted": True,
                        "reason": "visible body paragraph missing",
                    }
                ),
            }

    vlm = _MockVerifierVlm()
    reg = PolicyRegistry(tmp_path / "policy")
    report = asyncio.run(
        verify_branch(archive, vlm, branch, policy=reg.get_active())  # type: ignore[arg-type]
    )
    archive.close()

    assert len(vlm.created) == 1 and vlm.deleted == vlm.created
    assert report["posts_verified"] == 1
    assert report["posts_clean_vlm"] == 0
    assert report["silent_misses_caught"] == 1
    assert report["kv_hits"] == 4 and report["kv_attempts"] == 4
    mistakes = report["results"][0]["mistakes"]
    assert "headerless_clipped_top" in mistakes
    assert "missed_ad" in mistakes
    assert "graphic_text_as_title" in mistakes
    assert "missing_body" in mistakes

    html_doc = render_verification_report_html(report)
    assert "Silent Misses Caught" in html_doc
    assert "Strategic Supply Agreement" in html_doc
    assert "data:image/jpeg;base64," in html_doc


def test_adaptation_eval_split_rule_conflicts_and_per_subtask_adapters(
    tmp_path: Path,
) -> None:
    """Adaptation samples & their screen_groups are excluded from held-out eval; rule conflicts and subtask LoRAs work."""
    store = ValidationStore(tmp_path / "policy")
    reg = PolicyRegistry(tmp_path / "policy")

    img_a = _make_png_file(tmp_path / "screen_a.png", (10, 20, 30))
    img_b = _make_png_file(tmp_path / "screen_b.png", (50, 60, 70))
    img_c = _make_png_file(tmp_path / "screen_c.png", (90, 100, 110))

    # 1. Adaptation sample + another eval sample sharing the same screen_group (must also be excluded!)
    ex_adapt = store.upsert_example(
        subtask="extract_post",
        image_path=img_a,
        reference={"expected_is_ad": True},
        bucket="hard_regression",
        split="adaptation",
        rule_id="rule_keep_ads",
        source_branch="run/feed_gather/b1",
        source_seq=54,
        screen_group="grp_adobe",
    )
    assert (
        ex_adapt.trajectory_uri
        == "vii-traj://run/feed_gather/b1#seq=54&subtask=extract_post"
    )

    ex_same_group = store.upsert_example(
        subtask="extract_post",
        image_path=img_b,
        reference={"expected_is_ad": True},
        bucket="hard_regression",
        split="eval",
        rule_id="rule_keep_ads",
        screen_group="grp_adobe",
    )
    # Disjoint held-out eval sample belonging to an older rule
    ex_heldout = store.upsert_example(
        subtask="extract_post",
        image_path=img_c,
        reference={"expected_is_ad": False},
        bucket="hard_regression",
        split="eval",
        rule_id="rule_legacy_skip_ads",
        source_branch="run/feed_gather/b0",
        source_seq=12,
        screen_group="grp_disjoint",
    )

    # Candidate policy with per-subtask LoRA and rule_binding superseding rule_legacy_skip_ads
    cand = reg.create_candidate(
        label="per_task_ad_lora",
        kind="hybrid",
        subtask_adapter_overrides={"extract_post": "lora_extract_v1"},
        rule_bindings_append=[
            {
                "rule_id": "rule_keep_ads",
                "subtask": "extract_post",
                "supersedes_rule_id": "rule_legacy_skip_ads",
                "adaptation_samples": [ex_adapt.trajectory_uri],
            }
        ],
    )
    assert cand.adapter_for("extract_post") == "lora_extract_v1"
    assert cand.adapter_for("detect_visible_posts") is None

    # Held-out slice must exclude BOTH ex_adapt and ex_same_group, leaving only ex_heldout
    sliced = store.select_evaluation_slice(
        seed_key="test_split", full=True, exclude_policy_adaptation=cand
    )
    sliced_ids = [e.example_id for e in sliced]
    assert ex_adapt.example_id not in sliced_ids
    assert ex_same_group.example_id not in sliced_ids
    assert ex_heldout.example_id in sliced_ids

    stats = store.stats_summary()
    assert stats["by_split"]["adaptation"] == 1
    assert stats["by_split"]["eval"] == 2
    assert stats["by_rule_id"]["rule_legacy_skip_ads"] == 1

    # Paired comparison surfaces explicit rule_conflicts when regressed example has a rule_id
    base = reg.get_active()
    base_rep = {
        "pass_rate": 1.0,
        "results": [
            {
                "example_id": ex_heldout.example_id,
                "bucket": "hard_regression",
                "rule_id": "rule_legacy_skip_ads",
                "passed": True,
            }
        ],
    }
    cand_rep = {
        "pass_rate": 0.0,
        "results": [
            {
                "example_id": ex_heldout.example_id,
                "bucket": "hard_regression",
                "rule_id": "rule_legacy_skip_ads",
                "passed": False,
            }
        ],
    }
    cmp = compare_paired_evaluations(
        base_rep, cand_rep, baseline_policy=base, candidate_policy=cand
    )
    assert len(cmp["rule_conflicts"]) == 1
    rc = cmp["rule_conflicts"][0]
    assert rc["rule_id"] == "rule_legacy_skip_ads"
    assert rc["superseded_by_candidate"] is True
    assert "rule_conflicts=" in cmp["decision_reason"]
    store.close()


def test_validation_store_portable_and_migrated_blob_paths(tmp_path: Path) -> None:
    """ValidationStore stores portable blobs/<name> paths and auto-heals moved absolute paths."""
    import sqlite3

    store_dir = tmp_path / "vii_policy"
    store = ValidationStore(store_dir)
    img = _make_png_file(tmp_path / "shot.png", (40, 80, 120))
    ex = store.upsert_example(
        subtask="extract_post",
        image_path=img,
        reference={"expected_is_ad": False},
        bucket="easy_anchor",
    )
    # Stored path in SQLite is portable relative "blobs/<hash>.png", while resolved path is absolute and exists
    raw_row = store._conn.execute(
        "SELECT image_path FROM validation_examples WHERE example_id = ?",
        (ex.example_id,),
    ).fetchone()
    assert raw_row is not None and raw_row["image_path"].startswith("blobs/")
    assert Path(ex.image_path).is_file()
    blob_name = Path(ex.image_path).name

    # Simulate legacy stale absolute path from pre-rename ~/.local/share/vii-assistant/...
    stale_abs = f"/nonexistent/old/vii-assistant/visual_policy/blobs/{blob_name}"
    store._conn.execute(
        "UPDATE validation_examples SET image_path = ? WHERE example_id = ?",
        (stale_abs, ex.example_id),
    )
    store._conn.commit()
    store.close()

    # Re-opening ValidationStore automatically heals the stale absolute path
    reopened = ValidationStore(store_dir)
    healed = reopened.get_example(ex.example_id)
    assert healed is not None
    assert Path(healed.image_path).is_file()
    healed_raw = (
        sqlite3.connect(str(store_dir / "validation.db"))
        .execute(
            "SELECT image_path FROM validation_examples WHERE example_id = ?",
            (ex.example_id,),
        )
        .fetchone()
    )
    assert healed_raw is not None and healed_raw[0] == f"blobs/{blob_name}"
    reopened.close()

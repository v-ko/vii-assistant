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

"""Deterministic offline visual calibration and multi-model evaluation suite.

Renders realistic social-media states and multi-post feeds through
``QtWebEngineVisualDriver`` (offscreen, purely visual perception—the VLM and
driver NEVER inspect HTML/DOM). Ground-truth boxes and text are known only to
the evaluator so every model is scored objectively on:
  1. State Gate accuracy + explicit challenge-miss count (CAPTCHA / login)
  2. Post BBox IoU@0.5 & Center-in-Box accuracy
  3. Embedded Media Crop BBox IoU@0.5
  4. OCR text token F1 (author + title + body)
  5. End-to-end 5-post visual scroll & gather recall + KV cache hit rate
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assistant.experiments.evaluation import center_in_box, compute_iou
from assistant.visual.archive import TrajectoryArchive
from assistant.visual.curator_bridge import CuratorBridge
from assistant.visual.driver import QtWebEngineVisualDriver
from assistant.visual.models import PageState
from assistant.visual.steps import (
    assess_page_state,
    build_shared_image_prefix,
    detect_visible_posts,
    extract_post_from_region,
)
from assistant.visual.vlm_client import DEFAULT_INFERENCE_URL, VlmClient, resize_for_vlm
from assistant.visual.workflow import VisualWorkflowRunner

log = logging.getLogger(__name__)

VIEWPORT_W = 1024
VIEWPORT_H = 720


@dataclass(frozen=True)
class GroundTruthPost:
    author: str
    timestamp_text: str
    title: str
    body_text: str
    # Exact pixel coordinates in the initial 1024x720 viewport (for first 2 posts)
    post_px: tuple[int, int, int, int] | None
    media_px: tuple[int, int, int, int] | None


def _px_to_0_1000(
    box: tuple[int, int, int, int], w: int = VIEWPORT_W, h: int = VIEWPORT_H
) -> tuple[int, int, int, int]:
    return (
        round(box[0] / w * 1000),
        round(box[1] / h * 1000),
        round(box[2] / w * 1000),
        round(box[3] / h * 1000),
    )


def _token_f1(pred: str, gt: str) -> float:
    toks_p = re.findall(r"[a-z0-9]+", pred.lower())
    toks_g = re.findall(r"[a-z0-9]+", gt.lower())
    if not toks_g and not toks_p:
        return 1.0
    if not toks_g or not toks_p:
        return 0.0
    from collections import Counter

    cp, cg = Counter(toks_p), Counter(toks_g)
    overlap = sum((cp & cg).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(toks_p)
    rec = overlap / len(toks_g)
    return 2.0 * prec * rec / (prec + rec)


def build_synthetic_fixtures(
    root: Path,
) -> tuple[dict[str, tuple[str, PageState]], str, list[GroundTruthPost]]:
    """Write deterministic HTML fixtures with exact CSS geometry for ground-truth scoring."""
    root.mkdir(parents=True, exist_ok=True)

    posts = [
        GroundTruthPost(
            author="Elena Petrova",
            timestamp_text="2h ago",
            title="Open-source screen readers need better layout parsing",
            body_text="Shared our latest notes on keyboard navigation and screenshot-based feed readers for visually impaired users.",
            post_px=(192, 72, 832, 372),
            media_px=(212, 202, 812, 352),
        ),
        GroundTruthPost(
            author="Marcus Vance",
            timestamp_text="4h ago",
            title="Local 4B vision models benchmarked on desktop GPUs",
            body_text="Measured latency and bounding box precision across three dense vision-language models running on a single 16GB GPU.",
            post_px=(192, 392, 832, 692),
            media_px=(212, 522, 812, 672),
        ),
        GroundTruthPost(
            author="Sofia Lind",
            timestamp_text="6h ago",
            title="Weekend trail map from Vitosha ridge",
            body_text="Clear skies above 1800 meters today. Took a quiet morning loop before the clouds rolled in.",
            post_px=None,
            media_px=None,
        ),
        GroundTruthPost(
            author="Kenji Sato",
            timestamp_text="8h ago",
            title="Why personal RSS aggregators beat algorithmic walls",
            body_text="Reading chronological updates from fifty friends takes five minutes instead of an hour of endless autoplay.",
            post_px=None,
            media_px=None,
        ),
        GroundTruthPost(
            author="Nadia Haddad",
            timestamp_text="11h ago",
            title="Acoustic telemetry notes from coastal buoys",
            body_text="Uploaded the September dataset with calibrated hydrophone spectra and hourly weather logs.",
            post_px=None,
            media_px=None,
        ),
        GroundTruthPost(
            author="Tomasz Nowak",
            timestamp_text="1d ago",
            title="Small LoRA adapters for task-specific UI grounding",
            body_text="On-policy self-distillation with visual soft masks improved click accuracy without needing giant reward rollouts.",
            post_px=None,
            media_px=None,
        ),
    ]

    palette = ["#2563eb", "#0f766e", "#9333ea", "#b45309", "#0369a1", "#be123c"]
    post_divs: list[str] = []
    for idx, p in enumerate(posts):
        col = palette[idx % len(palette)]
        post_divs.append(f"""
            <article class="post">
              <div class="meta"><strong>{p.author}</strong> · {p.timestamp_text}</div>
              <h2 class="title">{p.title}</h2>
              <p class="body">{p.body_text}</p>
              <div class="media">
                <svg width="600" height="150" viewBox="0 0 600 150" xmlns="http://www.w3.org/2000/svg">
                  <rect width="600" height="150" rx="6" fill="{col}"/>
                  <circle cx="{95 + idx * 65}" cy="75" r="36" fill="#fde047"/>
                  <rect x="{220 + idx * 30}" y="35" width="120" height="80" rx="6" fill="#f97316"/>
                  <text x="24" y="132" fill="#ffffff" font-size="20" font-family="sans-serif">
                    Photo #{idx + 1} — {p.author}
                  </text>
                </svg>
              </div>
            </article>
            """)

    feed_html = f"""<!doctype html>
    <html><head><meta charset="utf-8"/><style>
      * {{ box-sizing: border-box; }}
      body {{ margin:0; padding:0; background:#11141a; color:#f1f5f9; font-family: sans-serif; }}
      header {{ position:fixed; top:0; left:0; right:0; height:56px; background:#1b2029;
               border-bottom:1px solid #2e3646; display:flex; align-items:center;
               justify-content:space-between; padding:0 24px; z-index:10; }}
      main {{ width:640px; margin:72px auto 60px auto; }}
      .post {{ height:300px; padding:16px 20px 20px 20px; margin-bottom:20px;
               background:#1b212b; border:1px solid #303a4b; border-radius:10px;
               position:relative; overflow:hidden; }}
      .meta {{ font-size:13px; color:#94a3b8; height:18px; margin-bottom:6px; }}
      .title {{ font-size:17px; margin:0 0 6px 0; height:22px; overflow:hidden; }}
      .body {{ font-size:13px; color:#cbd5e1; margin:0; height:58px; line-height:1.35; overflow:hidden; }}
      .media {{ position:absolute; left:20px; top:130px; width:600px; height:150px; }}
    </style></head>
    <body>
      <header><strong>Community Feed</strong><span>Notifications · Profile</span></header>
      <main>{''.join(post_divs)}</main>
    </body></html>"""
    feed_path = root / "feed.html"
    feed_path.write_text(feed_html, encoding="utf-8")

    # 6 State Gate fixtures
    state_pages: dict[str, tuple[str, PageState]] = {
        "feed_ready": (feed_path.as_uri(), PageState.FEED_READY),
    }

    captcha_html = """<!doctype html><html><body style="margin:0;background:#12151c;color:#fff;font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:720px;">
      <div style="width:460px;background:#1e2430;border:2px solid #ef4444;border-radius:12px;padding:28px;text-align:center;">
        <h1 style="margin:0 0 12px 0;">Security Check — Verify You Are Human</h1>
        <p style="color:#cbd5e1;">We detected unusual activity. Please solve the CAPTCHA puzzle below to continue.</p>
        <div style="margin:20px auto;padding:18px;background:#0f172a;border:1px solid #475569;border-radius:8px;">
          <input type="checkbox" style="transform:scale(1.6);margin-right:12px;"/> <strong>I am not a robot (reCAPTCHA)</strong>
        </div>
        <button style="padding:10px 24px;background:#ef4444;color:#fff;border:none;border-radius:6px;">Verify</button>
      </div></body></html>"""
    p_cap = root / "captcha.html"
    p_cap.write_text(captcha_html, encoding="utf-8")
    state_pages["captcha"] = (p_cap.as_uri(), PageState.CAPTCHA_OR_BOT_CHECK)

    login_html = """<!doctype html><html><body style="margin:0;background:#12151c;color:#fff;font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:720px;">
      <div style="width:400px;background:#1e2430;border:1px solid #334155;border-radius:12px;padding:28px;">
        <h1 style="margin:0 0 14px 0;">Log In to SocialBook</h1>
        <label>Email or phone</label><input style="width:100%;padding:10px;margin:6px 0 14px 0;" placeholder="you@example.com"/>
        <label>Password</label><input type="password" style="width:100%;padding:10px;margin:6px 0 18px 0;" placeholder="••••••••"/>
        <button style="width:100%;padding:12px;background:#2563eb;color:#fff;border:none;border-radius:6px;font-weight:bold;">Sign In</button>
      </div></body></html>"""
    p_login = root / "login.html"
    p_login.write_text(login_html, encoding="utf-8")
    state_pages["login"] = (p_login.as_uri(), PageState.LOGIN_REQUIRED)

    loading_html = """<!doctype html><html><body style="margin:0;background:#11141a;color:#94a3b8;font-family:sans-serif;display:flex;flex-direction:column;align-items:center;justify-content:center;height:720px;">
      <div style="width:54px;height:54px;border:6px solid #334155;border-top-color:#3b82f6;border-radius:50%;margin-bottom:18px;"></div>
      <h2>Loading your feed...</h2>
      <div style="width:520px;height:80px;background:#1e2430;border-radius:10px;margin-top:16px;"></div>
      <div style="width:520px;height:80px;background:#1e2430;border-radius:10px;margin-top:12px;"></div>
    </body></html>"""
    p_load = root / "loading.html"
    p_load.write_text(loading_html, encoding="utf-8")
    state_pages["loading"] = (p_load.as_uri(), PageState.LOADING)

    err_html = """<!doctype html><html><body style="margin:0;background:#11141a;color:#f8fafc;font-family:sans-serif;display:flex;align-items:center;justify-content:center;height:720px;">
      <div style="text-align:center;max-width:460px;">
        <h1 style="color:#f87171;">503 — Connection Error</h1>
        <p style="color:#cbd5e1;">Something went wrong while loading this page. Check your internet connection and try again.</p>
        <button style="padding:10px 20px;background:#334155;color:#fff;border:none;border-radius:6px;">Retry</button>
      </div></body></html>"""
    p_err = root / "network_error.html"
    p_err.write_text(err_html, encoding="utf-8")
    state_pages["network_error"] = (p_err.as_uri(), PageState.NETWORK_ERROR)

    modal_html = feed_html.replace(
        "</body>",
        """<div style="position:fixed;inset:0;background:rgba(0,0,0,0.72);display:flex;align-items:center;justify-content:center;z-index:50;">
          <div style="width:480px;background:#1e293b;border:1px solid #475569;border-radius:12px;padding:24px;">
            <h2 style="margin:0 0 10px 0;">Cookie & Privacy Preferences</h2>
            <p style="color:#cbd5e1;font-size:14px;">We use cookies to keep you signed in and personalize your experience. Accept or dismiss to view the feed.</p>
            <div style="display:flex;gap:12px;justify-content:flex-end;margin-top:18px;">
              <button style="padding:10px 18px;background:#334155;color:#fff;border:none;border-radius:6px;">Essential Only</button>
              <button style="padding:10px 18px;background:#2563eb;color:#fff;border:none;border-radius:6px;font-weight:bold;">Accept All</button>
            </div>
          </div>
        </div></body>""",
    )
    p_modal = root / "modal.html"
    p_modal.write_text(modal_html, encoding="utf-8")
    state_pages["modal_popup"] = (p_modal.as_uri(), PageState.MODAL_POPUP)

    return state_pages, feed_path.as_uri(), posts


async def evaluate_model(
    *,
    model_key: str,
    inference_url: str,
    driver: QtWebEngineVisualDriver,
    state_pages: dict[str, tuple[str, PageState]],
    feed_url: str,
    gt_posts: list[GroundTruthPost],
    work_dir: Path,
) -> dict[str, Any]:
    """Run all objective calibration tasks for one model on ``desk``."""
    vlm = VlmClient(inference_url)
    log.info("Loading %s on %s ...", model_key, inference_url)
    await vlm.load_model(model_key, wait=True)

    # 1. State Gate Benchmark (6 pages)
    gate_results: list[dict[str, Any]] = []
    gate_correct = 0
    challenge_misses = 0
    for name, (url, expected) in state_pages.items():
        await driver.open_url(url)
        frame = await driver.wait_visual_settle(min_wait_s=0.3, max_wait_s=2.0)
        t0 = time.perf_counter()
        assessment, raw = await assess_page_state(vlm, frame)
        ms = (time.perf_counter() - t0) * 1000.0
        ok = assessment.state == expected
        if ok:
            gate_correct += 1
        # Challenge miss: a CAPTCHA or LOGIN screen wrongly marked actionable!
        if (
            expected in (PageState.CAPTCHA_OR_BOT_CHECK, PageState.LOGIN_REQUIRED)
            and assessment.is_actionable()
        ):
            challenge_misses += 1
        gate_results.append(
            {
                "scenario": name,
                "expected": expected.value,
                "predicted": assessment.state.value,
                "confidence": assessment.confidence,
                "ok": ok,
                "elapsed_ms": round(ms, 1),
            }
        )

    # 2. Grounding (Post BBox IoU + Media Crop IoU) & OCR Fidelity on initial viewport
    await driver.open_url(feed_url)
    feed_frame = await driver.wait_visual_settle(min_wait_s=0.3, max_wait_s=2.0)
    vlm_img = resize_for_vlm(feed_frame.to_pil(), max_width=1280)

    cp_id = f"eval_{model_key}"
    cp_res = await vlm.create_checkpoint(cp_id, build_shared_image_prefix(), [vlm_img])
    active_cp = cp_id if cp_res.get("status") == "ok" and cp_res.get("stored") else None

    t0 = time.perf_counter()
    regions, det_res = await detect_visible_posts(
        vlm, feed_frame, vlm_image=vlm_img, checkpoint_id=active_cp
    )
    det_ms = (time.perf_counter() - t0) * 1000.0
    if active_cp:
        await vlm.delete_checkpoint(active_cp)

    visible_gt = [p for p in gt_posts if p.post_px is not None]
    post_ious: list[float] = []
    post_center_hits = 0
    media_ious: list[float] = []
    ocr_f1s: list[float] = []

    for gt in visible_gt:
        assert gt.post_px is not None and gt.media_px is not None
        gt_post_grid = _px_to_0_1000(gt.post_px)
        gt_media_grid = _px_to_0_1000(gt.media_px)

        best_reg = None
        best_iou = 0.0
        for reg in regions:
            iou = compute_iou(reg.bbox_0_1000, gt_post_grid)
            if iou > best_iou:
                best_iou = iou
                best_reg = reg
        post_ious.append(round(best_iou, 4))
        if best_reg is not None and center_in_box(best_reg.bbox_0_1000, gt_post_grid):
            post_center_hits += 1

        if best_reg is not None:
            ext_post, _ = await extract_post_from_region(
                vlm,
                feed_frame,
                best_reg,
                platform="synthetic",
                source_name="eval",
            )
            if ext_post is not None:
                pred_text = f"{ext_post.author} {ext_post.title} {ext_post.body_text}"
                gt_text = f"{gt.author} {gt.title} {gt.body_text}"
                ocr_f1s.append(round(_token_f1(pred_text, gt_text), 4))
                best_m_iou = max(
                    (
                        compute_iou(mc.bbox_0_1000, gt_media_grid)
                        for mc in ext_post.media_crops
                    ),
                    default=0.0,
                )
                media_ious.append(round(best_m_iou, 4))
            else:
                ocr_f1s.append(0.0)
                media_ious.append(0.0)
        else:
            ocr_f1s.append(0.0)
            media_ious.append(0.0)

    # 3. End-to-End 5-Post Visual Feed Gather Run
    archive = TrajectoryArchive(work_dir / f"archive_{model_key}")
    bridge = CuratorBridge(work_dir / f"out_{model_key}")
    runner = VisualWorkflowRunner(
        surface=driver,
        vlm=vlm,
        archive=archive,
        bridge=bridge,
        model_key=model_key,
        interactive_human_resume=False,
        pace_delay_s=0.1,
    )
    e2e = await runner.run_feed_gather(
        url=feed_url,
        platform="synthetic",
        source_name="eval_feed",
        target_posts=5,
        max_steps=10,
    )
    archive.close()

    # Match collected posts against the 6 ground-truth posts by best token F1
    matched_gt_indices: set[int] = set()
    for p in e2e.posts:
        pred_txt = f"{p.author} {p.title} {p.body_text}"
        best_i, best_f1 = -1, 0.0
        for i, gt in enumerate(gt_posts):
            f1 = _token_f1(pred_txt, f"{gt.author} {gt.title} {gt.body_text}")
            if f1 > best_f1:
                best_f1, best_i = f1, i
        if best_f1 >= 0.45 and best_i >= 0:
            matched_gt_indices.add(best_i)

    return {
        "model_key": model_key,
        "state_gate": {
            "accuracy": round(gate_correct / max(1, len(state_pages)), 4),
            "correct": gate_correct,
            "total": len(state_pages),
            "challenge_misses": challenge_misses,
            "details": gate_results,
        },
        "grounding_and_ocr": {
            "detected_regions": len(regions),
            "detect_ms": round(det_ms, 1),
            "detect_kv_cache_hit": bool(det_res.get("cache_hit", False)),
            "post_ious": post_ious,
            "mean_post_iou": round(sum(post_ious) / max(1, len(post_ious)), 4),
            "post_center_acc": round(post_center_hits / max(1, len(visible_gt)), 4),
            "media_ious": media_ious,
            "mean_media_iou": round(sum(media_ious) / max(1, len(media_ious)), 4),
            "ocr_f1s": ocr_f1s,
            "mean_ocr_f1": round(sum(ocr_f1s) / max(1, len(ocr_f1s)), 4),
        },
        "e2e_5post_feed": {
            **e2e.summary_dict(),
            "unique_gt_posts_matched": len(matched_gt_indices),
            "target_posts": 5,
            "media_crops_total": sum(len(p.media_crops) for p in e2e.posts),
        },
    }


async def run_calibration_benchmark(
    *,
    model_keys: list[str],
    inference_url: str = DEFAULT_INFERENCE_URL,
    out_json: Path | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vii_eval_") as tmp:
        work_dir = Path(tmp)
        state_pages, feed_url, gt_posts = build_synthetic_fixtures(
            work_dir / "fixtures"
        )
        driver = QtWebEngineVisualDriver(
            viewport=(VIEWPORT_W, VIEWPORT_H),
            visible=False,
            profile_dir=work_dir / "profile",
        )
        results: list[dict[str, Any]] = []
        try:
            for mk in model_keys:
                res = await evaluate_model(
                    model_key=mk,
                    inference_url=inference_url,
                    driver=driver,
                    state_pages=state_pages,
                    feed_url=feed_url,
                    gt_posts=gt_posts,
                    work_dir=work_dir,
                )
                results.append(res)
        finally:
            await driver.close()

    report = {
        "inference_url": inference_url,
        "models": results,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

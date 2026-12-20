"""Atomic VLM verification subtasks, mistake aggregation, and visual HTML reports.

Implements Level 2 of the Adaptation Ladder: small, single-question visual
verification calls (reusing ONE shared KV visual checkpoint per post crop on
``desk``) that catch semantic mistakes deterministic text heuristics miss,
aggregate failure patterns, and render compact, fast-to-perceive visual reports.
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from assistant.visual.archive import TrajectoryArchive
from assistant.visual.registry import PolicyRegistry, PolicyVersion
from assistant.visual.steps import build_question_messages, build_shared_image_prefix
from assistant.visual.subtasks import (
    SHARED_VISUAL_SYSTEM_PROMPT,
    get_subtask_spec,
)
from assistant.visual.supervision import (
    SubtaskTrajectoryUnit,
    audit_branch,
    extract_trajectory_units,
)
from assistant.visual.vlm_client import VlmClient, resize_for_vlm

log = logging.getLogger(__name__)


# ── Mistake Taxonomy & Adaptation Ladder Mapping ────────────────────────────

VERIFIER_CATALOG: dict[str, dict[str, str]] = {
    "verify_post_header": {
        "short_name": "Post Header",
        "question": "Is the top header (author/subreddit + timestamp or Ad label) visible inside the crop?",
        "fail_label": "Header clipped off",
        "pass_label": "Header visible",
    },
    "verify_ad_cues": {
        "short_name": "Ad Cues",
        "question": "Does the card show sponsored cues (Ad/Promoted label, CTA pill, or advertiser domain bar)?",
        "fail_label": "Ad flag mismatch",
        "pass_label": "Ad flag matches",
    },
    "verify_title_is_card_headline": {
        "short_name": "Card Headline",
        "question": "Is the extracted title the card's actual headline rather than text inside an embedded graphic?",
        "fail_label": "Not card headline",
        "pass_label": "Real headline",
    },
    "verify_body_not_omitted": {
        "short_name": "Body Recall",
        "question": "If visible body text appears below the headline, was it captured in body_text?",
        "fail_label": "Body text omitted",
        "pass_label": "Body complete",
    },
}

MISTAKE_CATALOG: dict[str, dict[str, str]] = {
    "missed_ad": {
        "label": "Missed Ad / Sponsored Card",
        "summary": "Extractor marked the card organic (is_ad=false), but visual ad cues (CTA button, domain bar, or Ad badge) were visible.",
        "severity": "high",
        "ladder_level": "L2 Verifier -> L1 Context",
        "fix_approach": "Surface CTA button and advertiser domain-bar cues in extract_post general context (L1), and keep verify_ad_cues (L2) as a catch-all gate.",
    },
    "headerless_clipped_top": {
        "label": "Headerless / Clipped-Top Tail",
        "summary": "The cropped card starts mid-post below the author/community header, so author and real headline were cut off at the top viewport edge.",
        "severity": "high",
        "ladder_level": "L1 Context + L2 Verifier",
        "fix_approach": "Tighten clipped_top framing in the feed detector/planner (L1) so scrolled-past tails are skipped, and reject headerless crops with verify_post_header (L2).",
    },
    "graphic_text_as_title": {
        "label": "Embedded Graphic Text Read as Title",
        "summary": "The extractor copied text from inside a meme, chart, or ad banner instead of the card's own headline.",
        "severity": "high",
        "ladder_level": "L1 Context -> L3 LoRA",
        "fix_approach": "Clarify headline vs. inner-image text distinction in general context (L1); escalate to a per-task LoRA (L3) if the 4B base model persists.",
    },
    "missing_body": {
        "label": "Omitted Visible Body Paragraph",
        "summary": "A readable paragraph appeared directly beneath the card headline, but body_text came back empty or incomplete.",
        "severity": "medium",
        "ladder_level": "L1 Context -> L3 LoRA",
        "fix_approach": "Reinforce body transcription below the headline in extract_post (L1), or distill recall via per-task OPSD LoRA (L3) on hard cases.",
    },
    "wrong_or_hallucinated": {
        "label": "Author / Title Mismatch or Hallucination",
        "summary": "Extracted author or title did not match the visible text on the card.",
        "severity": "high",
        "ladder_level": "L1 Context -> L3 LoRA",
        "fix_approach": "Replay with a strict literal-OCR hint; distill into a per-task LoRA (L3) if the base VLM repeats the misread.",
    },
    "false_ad_flag": {
        "label": "Organic Post Marked as Ad",
        "summary": "Extractor flagged an organic post as is_ad=true even though no commercial ad cues appeared on the card.",
        "severity": "medium",
        "ladder_level": "L1 Context",
        "fix_approach": "Tighten ad cue criteria in general context (L1) so organic discussions mentioning brands or products stay is_ad=false.",
    },
    "missing_post_url": {
        "label": "Missing Post Link",
        "summary": "Hovering over the card title did not surface a navigable link, leaving the item without a direct source URL.",
        "severity": "medium",
        "ladder_level": "Assistive I/O + L1",
        "fix_approach": "Usually downstream of a clipped-top card (no real title to hover). Fix clipped framing first, and check title_bbox placement for hover probing.",
    },
    "malformed_json": {
        "label": "Malformed JSON Output",
        "summary": "A model step emitted truncated or syntax-broken JSON before reaching a valid closing brace.",
        "severity": "medium",
        "ladder_level": "L1 Context",
        "fix_approach": "Keep compact single-line JSON formatting (v0007) and monitor token budget on dense multi-card frames.",
    },
    "promoted_ad_extracted": {
        "label": "Ad Label Leaked into Timestamp",
        "summary": "The legacy text audit saw an ad marker in timestamp_text (already normalized by the parser; harmless under keep-and-mark-ads policy).",
        "severity": "low",
        "ladder_level": "L1 Context",
        "fix_approach": "Keep timestamp_text empty on ads in extract_post (L1) and retire the legacy skip-ads audit warning for keep-and-mark runs.",
    },
    "ocr_subreddit_prefix_glitch": {
        "label": "Subreddit Prefix OCR Glitch",
        "summary": "Subreddit prefix was misread (e.g. '/r/askscience' or 't/...' instead of 'r/...').",
        "severity": "low",
        "ladder_level": "L1 Context / L3 LoRA",
        "fix_approach": "Test a general literal prefix rule in replay; register as a small-OCR LoRA example (L3) if the 4B model repeats it.",
    },
    "verifier_parse_error": {
        "label": "Verifier Parse Failure",
        "summary": "One of the atomic VLM verification subtasks itself failed to return valid JSON.",
        "severity": "high",
        "ladder_level": "L2 Meta",
        "fix_approach": "Simplify the verifier prompt/schema until every atomic verifier hits 100% JSON parse reliability.",
    },
}


@dataclass
class PostVerificationResult:
    seq: int
    unit_id: str
    crop_bbox_0_1000: list[int] | None
    extracted: dict[str, Any]
    post_url: str
    heuristic_anomalies: list[str]
    verifiers: dict[str, dict[str, Any]]
    mistakes: list[str]
    caught_silently: (
        bool  # True when VLM verifiers caught a mistake old heuristics missed
    )
    latency_s: float
    kv_hits: int
    kv_attempts: int
    thumbnail_b64: str = ""  # JPEG base64 for compact visual report rendering

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _crop_unit_image(unit: SubtaskTrajectoryUnit) -> Image.Image | None:
    if not unit.image_path:
        return None
    p = Path(unit.image_path)
    if not p.is_file():
        return None
    img = Image.open(p).convert("RGB")
    if unit.crop_bbox_0_1000 is not None:
        w, h = img.size
        x1, y1, x2, y2 = unit.crop_bbox_0_1000
        cx1 = max(0, min(w - 1, round(x1 / 1000.0 * w)))
        cy1 = max(0, min(h - 1, round(y1 / 1000.0 * h)))
        cx2 = max(cx1 + 1, min(w, round(x2 / 1000.0 * w)))
        cy2 = max(cy1 + 1, min(h, round(y2 / 1000.0 * h)))
        img = img.crop((cx1, cy1, cx2, cy2))
    return img


def _encode_thumb_jpeg_b64(
    img: Image.Image, max_width: int = 640, max_height: int = 560
) -> str:
    thumb = img.copy()
    thumb.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=84, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def verify_post_unit(
    vlm: VlmClient,
    unit: SubtaskTrajectoryUnit,
    *,
    policy: PolicyVersion | None = None,
    use_kv_checkpoints: bool = True,
    max_vlm_width: int = 960,
    include_thumbnails: bool = True,
) -> PostVerificationResult:
    """Run all 3 atomic VLM verification subtasks on one extracted post crop."""
    t0 = time.monotonic()
    crop_img = _crop_unit_image(unit)
    extracted = dict(unit.parsed_result or {})
    tool_args = dict(unit.tool_arguments or {})
    post_url = str(tool_args.get("post_url") or "")
    sys_prompt = (
        policy.system_prompt if policy is not None else SHARED_VISUAL_SYSTEM_PROMPT
    )
    use_adapter = bool(policy.adapter_name) if policy is not None else False

    if crop_img is None:
        return PostVerificationResult(
            seq=unit.seq,
            unit_id=unit.unit_id,
            crop_bbox_0_1000=(
                list(unit.crop_bbox_0_1000) if unit.crop_bbox_0_1000 else None
            ),
            extracted=extracted,
            post_url=post_url,
            heuristic_anomalies=list(unit.anomalies),
            verifiers={},
            mistakes=["missing_screenshot"],
            caught_silently=False,
            latency_s=round(time.monotonic() - t0, 3),
            kv_hits=0,
            kv_attempts=0,
            thumbnail_b64="",
        )

    vlm_img = resize_for_vlm(crop_img, max_width=max_vlm_width)
    thumb_b64 = _encode_thumb_jpeg_b64(crop_img) if include_thumbnails else ""

    ckpt_id: str | None = None
    kv_hits = 0
    kv_attempts = 0
    if use_kv_checkpoints:
        ckpt_id = f"verify_{unit.seq}_{int(time.time() * 1000) % 100000}"
        try:
            ck_res = await vlm.create_checkpoint(
                ckpt_id,
                build_shared_image_prefix(sys_prompt),
                [vlm_img],
                use_adapter=use_adapter,
            )
            if not ck_res.get("stored"):
                ckpt_id = None
        except Exception as exc:  # noqa: BLE001
            log.debug(
                "Verifier KV checkpoint unavailable for seq %d: %s", unit.seq, exc
            )
            ckpt_id = None

    verifiers: dict[str, dict[str, Any]] = {}

    async def _run_subtask(name: str, question: str) -> dict[str, Any]:
        nonlocal kv_hits, kv_attempts
        spec = get_subtask_spec(name)
        msgs = build_question_messages(question, system_prompt=sys_prompt)
        if ckpt_id is not None:
            kv_attempts += 1
        res = await vlm.generate(
            msgs,
            [vlm_img],
            generation_params={
                "max_new_tokens": spec.max_new_tokens,
                "temperature": 0.0,
            },
            checkpoint_id=ckpt_id,
            use_adapter=use_adapter,
        )
        hit = bool(res.get("cache_hit") or res.get("checkpoint_hit", False))
        if ckpt_id is not None and hit:
            kv_hits += 1
        raw = str(res.get("text", ""))
        parsed, ok = spec.parser(raw)
        return {
            "parse_ok": ok,
            "parsed": parsed,
            "raw": raw,
            "checkpoint_hit": hit,
        }

    try:
        q_header = (
            policy.prompt_for("verify_post_header")
            if policy is not None
            else get_subtask_spec("verify_post_header").default_prompt
        )
        verifiers["verify_post_header"] = await _run_subtask(
            "verify_post_header", q_header
        )

        q_ad = (
            policy.prompt_for("verify_ad_cues")
            if policy is not None
            else get_subtask_spec("verify_ad_cues").default_prompt
        )
        verifiers["verify_ad_cues"] = await _run_subtask("verify_ad_cues", q_ad)

        ext_title = str(extracted.get("title", "")).strip()
        if ext_title:
            hl_tmpl = (
                policy.prompt_for("verify_title_is_card_headline")
                if policy is not None
                else get_subtask_spec("verify_title_is_card_headline").default_prompt
            )
            q_hl = hl_tmpl.format(title=repr(ext_title[:160]))
            verifiers["verify_title_is_card_headline"] = await _run_subtask(
                "verify_title_is_card_headline", q_hl
            )
        else:
            verifiers["verify_title_is_card_headline"] = {
                "parse_ok": True,
                "parsed": {
                    "is_card_headline": True,
                    "source_location": "card_headline",
                    "reason": "no extracted title to check",
                },
                "raw": "",
                "checkpoint_hit": False,
            }

        body_tmpl = (
            policy.prompt_for("verify_body_not_omitted")
            if policy is not None
            else get_subtask_spec("verify_body_not_omitted").default_prompt
        )
        q_body = body_tmpl.format(
            title=repr(ext_title[:160]),
            body_text=repr(str(extracted.get("body_text", ""))[:1200]),
        )
        verifiers["verify_body_not_omitted"] = await _run_subtask(
            "verify_body_not_omitted", q_body
        )
    finally:
        if ckpt_id is not None:
            try:
                await vlm.delete_checkpoint(ckpt_id)
            except Exception:  # noqa: BLE001
                pass

    # Derive structured mistake tags by comparing the 4 binary verifiers against extract_post output
    mistakes: list[str] = []
    if any(not v["parse_ok"] for v in verifiers.values()):
        mistakes.append("verifier_parse_error")

    vh = verifiers["verify_post_header"].get("parsed") or {}
    va = verifiers["verify_ad_cues"].get("parsed") or {}
    vhl = verifiers["verify_title_is_card_headline"].get("parsed") or {}
    vbd = verifiers["verify_body_not_omitted"].get("parsed") or {}

    if verifiers["verify_post_header"]["parse_ok"] and vh.get("has_header") is False:
        mistakes.append("headerless_clipped_top")

    ext_is_ad = bool(extracted.get("is_ad", False))
    if verifiers["verify_ad_cues"]["parse_ok"]:
        v_is_ad = bool(va.get("is_ad", False))
        if not ext_is_ad and v_is_ad:
            mistakes.append("missed_ad")
        elif ext_is_ad and not v_is_ad:
            mistakes.append("false_ad_flag")

    if (
        verifiers["verify_title_is_card_headline"]["parse_ok"]
        and vhl.get("is_card_headline") is False
    ):
        loc = str(vhl.get("source_location") or "embedded_graphic")
        mistakes.append(
            "graphic_text_as_title"
            if loc == "embedded_graphic"
            else "wrong_or_hallucinated"
        )

    if (
        verifiers["verify_body_not_omitted"]["parse_ok"]
        and vbd.get("body_omitted") is True
    ):
        mistakes.append("missing_body")

    vlm_caught = bool(mistakes)
    caught_silently = vlm_caught and len(unit.anomalies) == 0

    return PostVerificationResult(
        seq=unit.seq,
        unit_id=unit.unit_id,
        crop_bbox_0_1000=list(unit.crop_bbox_0_1000) if unit.crop_bbox_0_1000 else None,
        extracted={
            "author": extracted.get("author", ""),
            "timestamp_text": extracted.get("timestamp_text", ""),
            "title": extracted.get("title", ""),
            "body_text": str(extracted.get("body_text", ""))[:600],
            "is_ad": ext_is_ad,
            "vote_count": extracted.get("vote_count", ""),
        },
        post_url=post_url,
        heuristic_anomalies=list(unit.anomalies),
        verifiers=verifiers,
        mistakes=sorted(set(mistakes)),
        caught_silently=caught_silently,
        latency_s=round(time.monotonic() - t0, 3),
        kv_hits=kv_hits,
        kv_attempts=kv_attempts,
        thumbnail_b64=thumb_b64,
    )


async def verify_branch(
    archive: TrajectoryArchive,
    vlm: VlmClient,
    branch_name: str,
    *,
    policy: PolicyVersion | None = None,
    max_posts: int | None = None,
    use_kv_checkpoints: bool = True,
    include_thumbnails: bool = True,
    persist_analysis: bool = True,
) -> dict[str, Any]:
    """Run atomic VLM verifiers across all extracted posts in ``branch_name`` and aggregate mistakes."""
    t0 = time.monotonic()
    reg = PolicyRegistry()
    active_policy = policy or reg.get_active()
    await vlm.load_model(active_policy.model_key, wait=True)

    run_meta, units, _ = extract_trajectory_units(archive, branch_name)
    audit = audit_branch(archive, branch_name)
    ext_units = [u for u in units if u.subtask == "extract_post"]
    if max_posts is not None and max_posts > 0:
        ext_units = ext_units[:max_posts]

    post_results: list[PostVerificationResult] = []
    for u in ext_units:
        res = await verify_post_unit(
            vlm,
            u,
            policy=active_policy,
            use_kv_checkpoints=use_kv_checkpoints,
            include_thumbnails=include_thumbnails,
        )
        post_results.append(res)

    # Aggregate mistake counts (VLM verifier mistakes + non-extract structural audit anomalies)
    vlm_mistake_counts: dict[str, int] = {}
    parse_stats: dict[str, dict[str, int]] = {
        "verify_post_header": {"ok": 0, "total": 0},
        "verify_ad_cues": {"ok": 0, "total": 0},
        "verify_title_is_card_headline": {"ok": 0, "total": 0},
        "verify_body_not_omitted": {"ok": 0, "total": 0},
    }
    kv_hits_total = 0
    kv_attempts_total = 0
    clean_posts = 0
    silent_misses = 0

    for pr in post_results:
        kv_hits_total += pr.kv_hits
        kv_attempts_total += pr.kv_attempts
        if not pr.mistakes:
            clean_posts += 1
        if pr.caught_silently:
            silent_misses += 1
        for m in pr.mistakes:
            vlm_mistake_counts[m] = vlm_mistake_counts.get(m, 0) + 1
        for vname, st in parse_stats.items():
            if vname in pr.verifiers:
                st["total"] += 1
                if pr.verifiers[vname].get("parse_ok"):
                    st["ok"] += 1

    # Merge structural heuristic anomalies (e.g. malformed_json on detect, missing_post_url)
    combined_counts: dict[str, int] = dict(vlm_mistake_counts)
    for tag, cnt in (audit.get("anomalies_by_tag") or {}).items():
        if tag not in combined_counts:
            combined_counts[tag] = int(cnt)

    taxonomy: list[dict[str, Any]] = []
    for tag, count in sorted(combined_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        meta = MISTAKE_CATALOG.get(
            tag,
            {
                "label": tag.replace("_", " ").title(),
                "summary": "Detected during post verification or trajectory audit.",
                "severity": "medium",
                "ladder_level": "L1 Context",
                "fix_approach": "Inspect flagged crops and run privileged counterfactual replay.",
            },
        )
        taxonomy.append(
            {
                "tag": tag,
                "count": count,
                "source": (
                    "vlm_verifier" if tag in vlm_mistake_counts else "heuristic_audit"
                ),
                **meta,
            }
        )

    total_posts = len(post_results)
    report: dict[str, Any] = {
        "branch": branch_name,
        "run_model": run_meta.get("model", ""),
        "verifier_model": active_policy.model_key,
        "policy_version": active_policy.version_id,
        "posts_verified": total_posts,
        "posts_clean_vlm": clean_posts,
        "vlm_clean_rate": round(clean_posts / total_posts, 4) if total_posts else 1.0,
        "posts_with_vlm_mistakes": total_posts - clean_posts,
        "silent_misses_caught": silent_misses,
        "kv_hits": kv_hits_total,
        "kv_attempts": kv_attempts_total,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "verifier_parse_stats": parse_stats,
        "heuristic_audit_summary": {
            "post_acceptance_rate": audit.get("post_acceptance_rate"),
            "step_acceptance_rate": audit.get("step_acceptance_rate"),
            "anomalies_by_tag": audit.get("anomalies_by_tag") or {},
        },
        "mistake_taxonomy": taxonomy,
        "results": [r.to_dict() for r in post_results],
    }
    if persist_analysis:
        try:
            from assistant.visual.analysis_store import AnalysisStore

            AnalysisStore(archive.root_dir).save_verification(branch_name, report)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Could not persist verification analysis for %s: %s", branch_name, exc
            )
    return report


# ── Aggregated Visual HTML Report (Standalone Browser + T3 html_render) ─────


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _format_short_url(url: str) -> str:
    """Turn a raw URL (including giant ad redirect strings) into a scannable label."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        host = (parsed.netloc or "").replace("www.", "")
        path = parsed.path or ""
        if host.startswith("alb.reddit.com"):
            return "alb.reddit.com (ad click redirect)"
        short = f"{host}{path}".rstrip("/")
        return short if len(short) <= 58 else short[:55] + "…"
    except Exception:  # noqa: BLE001
        return url[:58]


def _verifier_flag_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    """Count how many posts each atomic verifier flagged (disagreed with extract_post)."""
    counts = {
        "verify_post_header": 0,
        "verify_ad_cues": 0,
        "verify_title_is_card_headline": 0,
        "verify_body_not_omitted": 0,
    }
    for r in results:
        ext = r.get("extracted") or {}
        ver = r.get("verifiers") or {}
        vh = ver.get("verify_post_header") or {}
        if vh.get("parse_ok") and (vh.get("parsed") or {}).get("has_header") is False:
            counts["verify_post_header"] += 1
        va = ver.get("verify_ad_cues") or {}
        if va.get("parse_ok") and bool(
            (va.get("parsed") or {}).get("is_ad", False)
        ) != bool(ext.get("is_ad", False)):
            counts["verify_ad_cues"] += 1
        vhl = ver.get("verify_title_is_card_headline") or {}
        if (
            vhl.get("parse_ok")
            and (vhl.get("parsed") or {}).get("is_card_headline") is False
        ):
            counts["verify_title_is_card_headline"] += 1
        vbd = ver.get("verify_body_not_omitted") or {}
        if (
            vbd.get("parse_ok")
            and (vbd.get("parsed") or {}).get("body_omitted") is True
        ):
            counts["verify_body_not_omitted"] += 1
    return counts


def _clean_reason(raw_reason: str, fallback: str) -> str:
    """Replace placeholder 'short cue' strings emitted by terse 4B runs with clearer wording."""
    text = (raw_reason or "").strip()
    if not text or text.lower() in {"short cue", "short", "n/a", "none"}:
        return fallback
    return text


def render_verification_report_html(report: dict[str, Any]) -> str:
    """Render a calm, readable, interactive self-contained HTML verification report.

    Designed for both:
    - Direct standalone viewing in Chrome/Firefox/VS Code Live Preview (centered editorial
      layout, automatic light/dark scheme + manual toggle, zoom lightbox, instant filters).
    - Inline embedding inside T3 ``html_render`` (transparent html/body inheriting T3 theme
      CSS variables, no outer frame or banner).
    """
    branch_raw = str(report.get("branch", ""))
    branch = _esc(branch_raw)
    short_branch = _esc(branch_raw.split("/")[-1] if "/" in branch_raw else branch_raw)
    vmodel = _esc(report.get("verifier_model", ""))
    rmodel = _esc(report.get("run_model", "") or report.get("verifier_model", ""))
    policy = _esc(report.get("policy_version", ""))
    total = int(report.get("posts_verified", 0))
    clean = int(report.get("posts_clean_vlm", 0))
    flagged = int(report.get("posts_with_vlm_mistakes", 0))
    silent = int(report.get("silent_misses_caught", 0))
    clean_pct = round(float(report.get("vlm_clean_rate", 1.0)) * 100.0, 1)
    kv_hits = int(report.get("kv_hits", 0))
    kv_att = int(report.get("kv_attempts", 0))
    kv_pct = round((kv_hits / kv_att) * 100.0) if kv_att else 0
    elapsed = report.get("elapsed_s", 0.0)

    results = list(report.get("results") or [])
    pstats = report.get("verifier_parse_stats") or {}
    num_checks = max(1, len(pstats) or 4)
    flag_counts = _verifier_flag_counts(results)

    # ── 1. Atomic Verifier Overview Cards ────────────────────────────────────
    verifier_cards_html: list[str] = []
    for vname, meta in VERIFIER_CATALOG.items():
        st = pstats.get(vname) or {"ok": 0, "total": total}
        ok_n = int(st.get("ok", 0))
        tot_n = int(st.get("total", 0))
        fl_n = flag_counts.get(vname, 0)
        fl_cls = "vsum-stat-flag" if fl_n > 0 else "vsum-stat-ok"
        fl_txt = f"{fl_n} flagged" if fl_n > 0 else "0 flagged"
        verifier_cards_html.append(f"""
            <div class="vsum-card">
              <div class="vsum-top">
                <span class="vsum-name">{_esc(meta['short_name'])}</span>
                <span class="vsum-json">{ok_n}/{tot_n} JSON</span>
              </div>
              <p class="vsum-q">{_esc(meta['question'])}</p>
              <div class="vsum-foot">
                <span class="vsum-stat {fl_cls}">{fl_txt}</span>
                <code class="vsum-id">{_esc(vname)}</code>
              </div>
            </div>
            """)

    # ── 2. Calm, Structured Mistake Taxonomy & Fix Approach ──────────────────
    taxonomy: list[dict[str, Any]] = list(report.get("mistake_taxonomy") or [])
    max_cnt = max((int(t.get("count", 0)) for t in taxonomy), default=1)

    # Also build quick count of posts matching each tag so click-to-filter tells the truth
    post_tag_counts: dict[str, int] = {}
    for r in results:
        combined_tags = set(r.get("mistakes") or []) | set(
            r.get("heuristic_anomalies") or []
        )
        for t in combined_tags:
            post_tag_counts[t] = post_tag_counts.get(t, 0) + 1

    tax_rows_html: list[str] = []
    for item in taxonomy:
        tag = str(item.get("tag", ""))
        cat = MISTAKE_CATALOG.get(tag, {})
        cnt = int(item.get("count", 0))
        pct_w = max(6, round((cnt / max(1, max_cnt)) * 100))
        sev = str(item.get("severity") or cat.get("severity") or "medium")
        src = str(item.get("source", "vlm_verifier"))
        label = str(cat.get("label") or item.get("label") or tag)
        summary = str(item.get("summary") or cat.get("summary") or "")
        ladder = str(
            cat.get("ladder_level") or item.get("ladder_level") or "L1 Context"
        )
        fix_text = str(cat.get("fix_approach") or item.get("fix_approach") or "")
        sev_label = (
            "High" if sev == "high" else ("Medium" if sev == "medium" else "Low")
        )
        sev_cls = f"sev-{sev if sev in ('high', 'medium', 'low') else 'medium'}"
        src_label = "VLM verifier" if src == "vlm_verifier" else "Text audit"
        filterable = post_tag_counts.get(tag, 0) > 0
        row_cls = "tax-row tax-clickable" if filterable else "tax-row tax-nonpost"
        filter_hint = (
            f'<span class="tax-filter-hint">Show {post_tag_counts[tag]} post{"s" if post_tag_counts[tag] != 1 else ""} ↓</span>'
            if filterable
            else '<span class="tax-filter-hint muted">Step-level (non-post)</span>'
        )
        tax_rows_html.append(f"""
            <div class="{row_cls}" data-tax-tag="{_esc(tag)}" data-filterable="{'1' if filterable else '0'}" {'role="button" tabindex="0"' if filterable else ''}>
              <div class="tax-col-what">
                <div class="tax-heading">
                  <span class="tax-name">{_esc(label)}</span>
                  <span class="tag-sev {sev_cls}">{sev_label}</span>
                  <span class="tag-neutral">{src_label}</span>
                </div>
                {f'<p class="tax-summary">{_esc(summary)}</p>' if summary else ''}
              </div>
              <div class="tax-col-freq">
                <div class="tax-count-line">
                  <span class="tax-count">{cnt}</span>
                  <span class="tax-unit">hit{"s" if cnt != 1 else ""}</span>
                </div>
                <div class="bar-track"><div class="bar-fill" style="width:{pct_w}%"></div></div>
                {filter_hint}
              </div>
              <div class="tax-col-fix">
                <div class="tax-fix-head">
                  <span class="tag-ladder">{_esc(ladder)}</span>
                </div>
                <p class="tax-fix">{_esc(fix_text)}</p>
              </div>
            </div>
            """)

    if not tax_rows_html:
        tax_rows_html.append(
            '<div class="empty">Zero mistakes detected across all verifiers and heuristics.</div>'
        )

    # ── 3. Post-by-Post Inspector Cards (All Posts, Smart Default Filter) ────
    vlm_flagged_n = sum(1 for r in results if r.get("mistakes"))
    silent_n = sum(1 for r in results if r.get("caught_silently"))
    heur_only_n = sum(
        1 for r in results if not r.get("mistakes") and r.get("heuristic_anomalies")
    )
    clean_n = sum(
        1 for r in results if not r.get("mistakes") and not r.get("heuristic_anomalies")
    )
    default_filter = "vlm_flagged" if vlm_flagged_n > 0 else "all"

    # Sort: silent catches first -> other VLM flagged -> heuristic-only -> clean (by seq)
    def _sort_key(r: dict[str, Any]) -> tuple[int, int, int]:
        if r.get("caught_silently"):
            bucket = 0
        elif r.get("mistakes"):
            bucket = 1
        elif r.get("heuristic_anomalies"):
            bucket = 2
        else:
            bucket = 3
        return (bucket, -len(r.get("mistakes") or []), int(r.get("seq", 0)))

    sorted_results = sorted(results, key=_sort_key)

    cards_html: list[str] = []
    for r in sorted_results:
        seq = int(r.get("seq", 0))
        ext = r.get("extracted") or {}
        ver = r.get("verifiers") or {}
        vh = (ver.get("verify_post_header") or {}).get("parsed") or {}
        va = (ver.get("verify_ad_cues") or {}).get("parsed") or {}
        vhl = (ver.get("verify_title_is_card_headline") or {}).get("parsed") or {}
        vbd = (ver.get("verify_body_not_omitted") or {}).get("parsed") or {}
        vf_legacy = (ver.get("verify_extraction_fidelity") or {}).get("parsed") or {}

        mistakes = list(r.get("mistakes") or [])
        heur_anoms = list(r.get("heuristic_anomalies") or [])
        all_tags = mistakes + [t for t in heur_anoms if t not in mistakes]
        is_silent = bool(r.get("caught_silently"))
        has_vlm_flag = bool(mistakes)
        is_heur_only = (not has_vlm_flag) and bool(heur_anoms)
        is_clean = (not has_vlm_flag) and (not heur_anoms)

        if has_vlm_flag:
            cat_bucket = "vlm_flagged"
        elif is_heur_only:
            cat_bucket = "heur_only"
        else:
            cat_bucket = "clean"

        hidden_attr = (
            " hidden" if (default_filter == "vlm_flagged" and not has_vlm_flag) else ""
        )

        # Status & tag pills
        status_pills: list[str] = []
        if is_silent:
            status_pills.append(
                '<span class="badge-silent">Silent miss · caught by VLM</span>'
            )
        elif has_vlm_flag:
            status_pills.append('<span class="badge-fail">Flagged by VLM</span>')
        elif is_heur_only:
            status_pills.append('<span class="badge-warn">Heuristic audit only</span>')
        else:
            status_pills.append(
                f'<span class="badge-pass">Passed all {num_checks} checks</span>'
            )

        for t in mistakes:
            t_label = MISTAKE_CATALOG.get(t, {}).get("label", t)
            status_pills.append(
                f'<span class="tag-mistake" title="{_esc(t)}">{_esc(t_label)}</span>'
            )
        for t in heur_anoms:
            if t not in mistakes:
                t_label = MISTAKE_CATALOG.get(t, {}).get("label", t)
                status_pills.append(
                    f'<span class="tag-heur" title="{_esc(t)}">{_esc(t_label)}</span>'
                )

        # Screenshot crop
        thumb_b64 = r.get("thumbnail_b64") or ""
        bbox = r.get("crop_bbox_0_1000")
        bbox_str = f"[{', '.join(str(x) for x in bbox)}]" if bbox else "full frame"
        if thumb_b64:
            thumb_html = (
                f'<button type="button" class="thumb-btn" data-zoom-seq="{seq}" aria-label="Zoom screenshot for seq {seq}">'
                f'<img class="thumb-img" src="data:image/jpeg;base64,{thumb_b64}" alt="Captured post crop for seq {seq}" loading="lazy" />'
                f'<span class="thumb-zoom-hint">Click to zoom</span>'
                f"</button>"
            )
        else:
            thumb_html = '<div class="thumb-empty">No screenshot crop saved</div>'

        # Extracted fields
        ext_title = str(ext.get("title") or "").strip()
        ext_author = str(ext.get("author") or "").strip()
        ext_body = str(ext.get("body_text") or "").strip()
        ext_ts = str(ext.get("timestamp_text") or "").strip()
        ext_votes = str(ext.get("vote_count") or "").strip()
        ext_is_ad = bool(ext.get("is_ad", False))
        post_url = str(r.get("post_url") or "").strip()
        short_url = _format_short_url(post_url)

        title_display = (
            _esc(ext_title)
            if ext_title
            else '<span class="val-missing">(empty title)</span>'
        )
        author_display = (
            _esc(ext_author)
            if ext_author
            else '<span class="val-missing">(none)</span>'
        )
        url_display = (
            f'<a class="ext-link" href="{_esc(post_url)}" target="_blank" rel="noopener noreferrer" title="{_esc(post_url)}">{_esc(short_url)}</a>'
            if post_url
            else '<span class="val-missing">missing</span>'
        )

        body_block = ""
        if ext_body:
            body_block = (
                f'<div class="ext-body"><span class="ext-k">Body text</span>'
                f'<p class="ext-body-text">{_esc(ext_body)}</p></div>'
            )
        elif "missing_body" in mistakes:
            body_block = (
                '<div class="ext-body ext-body-missing"><span class="ext-k">Body text</span>'
                '<p class="ext-body-text val-missing">(empty — extractor omitted visible paragraph)</p></div>'
            )

        # 4 Atomic Verifier Verdicts with full human-readable reasons
        h_ok = vh.get("has_header") is True
        h_reason = _clean_reason(
            str(vh.get("reason") or ""),
            (
                "Author/community header visible at top of crop."
                if h_ok
                else "Top author/community header is clipped outside this crop."
            ),
        )

        a_is_ad = va.get("is_ad") is True
        a_match = a_is_ad == ext_is_ad
        ad_cues = [str(c) for c in (va.get("cues") or []) if c]
        ad_cues_tag = f"Cues: {', '.join(ad_cues)}. " if ad_cues else ""
        a_fallback = (
            "Matches extracted ad status."
            if a_match
            else (
                "Visual ad cues present, but extractor set is_ad=false."
                if a_is_ad
                else "No ad cues visible, but extractor set is_ad=true."
            )
        )
        a_reason = ad_cues_tag + _clean_reason(str(va.get("reason") or ""), a_fallback)
        a_verdict_label = (
            f"{'Ad' if a_is_ad else 'Organic'} · matches"
            if a_match
            else f"Saw {'Ad' if a_is_ad else 'Organic'} (ext {'Ad' if ext_is_ad else 'Organic'})"
        )

        hl_ok = (
            vhl.get("is_card_headline") is not False
            if vhl
            else vf_legacy.get("matches") is not False
        )
        hl_loc = str(
            vhl.get("source_location") or vf_legacy.get("error_kind") or "card_headline"
        )
        hl_reason = _clean_reason(
            str(vhl.get("reason") or ""),
            (
                "Extracted title matches the card headline."
                if hl_ok
                else f"Extracted title came from {hl_loc.replace('_', ' ')} instead of the card headline."
            ),
        )

        bd_ok = vbd.get("body_omitted") is not True
        bd_reason = _clean_reason(
            str(vbd.get("reason") or ""),
            (
                "No visible body paragraph was dropped."
                if bd_ok
                else "Visible body paragraph below headline was missing or truncated in extracted body_text."
            ),
        )

        # Fix guidance for flagged cards
        fix_notes: list[str] = []
        for t in all_tags:
            cat = MISTAKE_CATALOG.get(t)
            if cat and cat.get("fix_approach"):
                fix_notes.append(
                    f"<strong>{_esc(cat.get('ladder_level', 'Fix'))}:</strong> {_esc(cat['fix_approach'])}"
                )
        fix_block = (
            f'<div class="card-fix"><span class="card-fix-label">Adaptation plan</span><div>{"<br/>".join(fix_notes)}</div></div>'
            if fix_notes
            else ""
        )

        anchor_uri = f"vii-traj://{branch_raw}#seq={seq}&subtask=extract_post"
        raw_json = json.dumps(
            {
                "seq": seq,
                "unit_id": r.get("unit_id"),
                "crop_bbox_0_1000": bbox,
                "kv_hits": f"{r.get('kv_hits', 0)}/{r.get('kv_attempts', 0)}",
                "latency_s": r.get("latency_s", 0.0),
                "mistakes": mistakes,
                "heuristic_anomalies": heur_anoms,
                "verifiers": {
                    k: {"parse_ok": v.get("parse_ok"), "parsed": v.get("parsed")}
                    for k, v in ver.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )

        search_blob = " ".join(
            [
                f"seq {seq}",
                ext_title,
                ext_author,
                ext_body[:160],
                " ".join(all_tags),
            ]
        ).lower()

        cards_html.append(f"""
            <article class="post-card{' card-flagged' if has_vlm_flag else ''}"
              data-seq="{seq}"
              data-category="{cat_bucket}"
              data-silent="{'1' if is_silent else '0'}"
              data-tags="{_esc(','.join(all_tags))}"
              data-search="{_esc(search_blob)}"{hidden_attr}>
              <div class="post-media">
                <div class="thumb-frame">{thumb_html}</div>
                <div class="media-meta">
                  <span>bbox {_esc(bbox_str)}</span>
                  <span>{r.get('kv_hits', 0)}/{r.get('kv_attempts', 0)} KV · {r.get('latency_s', 0.0)}s</span>
                </div>
              </div>

              <div class="post-content">
                <header class="post-head">
                  <span class="seq-id">seq {seq}</span>
                  <div class="post-pills">{''.join(status_pills)}</div>
                </header>

                <div class="ext-box">
                  <div class="ext-title">{title_display}</div>
                  <dl class="ext-meta">
                    <div><dt>Author</dt><dd>{author_display}</dd></div>
                    <div><dt>Ad flag</dt><dd><code>is_ad={'true' if ext_is_ad else 'false'}</code></dd></div>
                    {f'<div><dt>Votes</dt><dd>{_esc(ext_votes)}</dd></div>' if ext_votes else ''}
                    {f'<div><dt>Time</dt><dd>{_esc(ext_ts)}</dd></div>' if ext_ts else ''}
                    <div class="ext-meta-url"><dt>Link</dt><dd>{url_display}</dd></div>
                  </dl>
                  {body_block}
                </div>

                <div class="verdict-grid">
                  <div class="verdict {'v-ok' if h_ok else 'v-bad'}">
                    <div class="verdict-top">
                      <span class="verdict-name">Post Header</span>
                      <span class="verdict-status">{'✓ Visible' if h_ok else '✗ Clipped'}</span>
                    </div>
                    <p class="verdict-reason">{_esc(h_reason)}</p>
                  </div>
                  <div class="verdict {'v-ok' if a_match else 'v-bad'}">
                    <div class="verdict-top">
                      <span class="verdict-name">Ad Cues</span>
                      <span class="verdict-status">{'✓ ' if a_match else '✗ '}{_esc(a_verdict_label)}</span>
                    </div>
                    <p class="verdict-reason">{_esc(a_reason)}</p>
                  </div>
                  <div class="verdict {'v-ok' if hl_ok else 'v-bad'}">
                    <div class="verdict-top">
                      <span class="verdict-name">Card Headline</span>
                      <span class="verdict-status">{'✓ Card headline' if hl_ok else '✗ ' + _esc(hl_loc.replace('_', ' '))}</span>
                    </div>
                    <p class="verdict-reason">{_esc(hl_reason)}</p>
                  </div>
                  <div class="verdict {'v-ok' if bd_ok else 'v-bad'}">
                    <div class="verdict-top">
                      <span class="verdict-name">Body Recall</span>
                      <span class="verdict-status">{'✓ Complete' if bd_ok else '✗ Omitted'}</span>
                    </div>
                    <p class="verdict-reason">{_esc(bd_reason)}</p>
                  </div>
                </div>

                {fix_block}

                <details class="raw-details">
                  <summary>Trajectory anchor &amp; raw verifier output</summary>
                  <div class="anchor-row">
                    <code class="anchor-uri">{_esc(anchor_uri)}</code>
                    <button type="button" class="copy-btn" data-copy="{_esc(anchor_uri)}">Copy URI</button>
                  </div>
                  <pre class="raw-json">{_esc(raw_json)}</pre>
                </details>
              </div>
            </article>
            """)

    if not cards_html:
        cards_html.append('<div class="empty">No extracted posts in this report.</div>')

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VLM Verification Report — {short_branch}</title>
<style>
  :root {{
    color-scheme: light dark;
    /* Calm Light Defaults (overridden by dark media query or T3 CSS variables) */
    --r-page-bg: #f6f7f9;
    --r-surface: var(--card, #ffffff);
    --r-surface-2: var(--popover, #f1f3f6);
    --r-surface-inset: var(--secondary, #eceff3);
    --r-border: var(--border, #e2e6ec);
    --r-border-strong: #c9d1dc;
    --r-fg: var(--foreground, #151922);
    --r-muted: var(--muted-foreground, #5a6475);
    --r-bar: #64748b;

    --r-ok-fg: var(--success, #15803d);
    --r-ok-bg: rgba(21, 128, 61, 0.08);
    --r-ok-bd: rgba(21, 128, 61, 0.22);

    --r-bad-fg: var(--destructive, #b91c1c);
    --r-bad-bg: var(--destructive-surface, rgba(185, 28, 28, 0.08));
    --r-bad-bd: rgba(185, 28, 28, 0.24);

    --r-warn-fg: var(--warning, #a16207);
    --r-warn-bg: var(--warning-surface, rgba(161, 98, 7, 0.09));
    --r-warn-bd: rgba(161, 98, 7, 0.25);

    --r-silent-fg: #6d28d9;
    --r-silent-bg: rgba(109, 40, 217, 0.08);
    --r-silent-bd: rgba(109, 40, 217, 0.24);

    --r-radius: var(--radius, 10px);
    --r-sans: var(--font-sans, -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif);
    --r-mono: var(--font-mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace);
  }}

  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --r-page-bg: #0e1116;
      --r-surface: var(--card, #151a22);
      --r-surface-2: var(--popover, #1b212c);
      --r-surface-inset: var(--secondary, #232a37);
      --r-border: var(--border, rgba(255, 255, 255, 0.10));
      --r-border-strong: rgba(255, 255, 255, 0.18);
      --r-fg: var(--foreground, #e7ebf3);
      --r-muted: var(--muted-foreground, #96a2b6);
      --r-bar: #7b8aa2;

      --r-ok-fg: var(--success, #4ade80);
      --r-ok-bg: rgba(74, 222, 128, 0.09);
      --r-ok-bd: rgba(74, 222, 128, 0.24);

      --r-bad-fg: var(--destructive, #f87171);
      --r-bad-bg: var(--destructive-surface, rgba(248, 113, 113, 0.10));
      --r-bad-bd: rgba(248, 113, 113, 0.26);

      --r-warn-fg: var(--warning, #fbbf24);
      --r-warn-bg: var(--warning-surface, rgba(251, 191, 36, 0.10));
      --r-warn-bd: rgba(251, 191, 36, 0.26);

      --r-silent-fg: #c4b5fd;
      --r-silent-bg: rgba(167, 139, 250, 0.13);
      --r-silent-bd: rgba(167, 139, 250, 0.30);
    }}
  }}

  :root[data-theme="dark"] {{
    --r-page-bg: #0e1116;
    --r-surface: #151a22;
    --r-surface-2: #1b212c;
    --r-surface-inset: #232a37;
    --r-border: rgba(255, 255, 255, 0.10);
    --r-border-strong: rgba(255, 255, 255, 0.18);
    --r-fg: #e7ebf3;
    --r-muted: #96a2b6;
    --r-bar: #7b8aa2;
    --r-ok-fg: #4ade80;
    --r-ok-bg: rgba(74, 222, 128, 0.09);
    --r-ok-bd: rgba(74, 222, 128, 0.24);
    --r-bad-fg: #f87171;
    --r-bad-bg: rgba(248, 113, 113, 0.10);
    --r-bad-bd: rgba(248, 113, 113, 0.26);
    --r-warn-fg: #fbbf24;
    --r-warn-bg: rgba(251, 191, 36, 0.10);
    --r-warn-bd: rgba(251, 191, 36, 0.26);
    --r-silent-fg: #c4b5fd;
    --r-silent-bg: rgba(167, 139, 250, 0.13);
    --r-silent-bd: rgba(167, 139, 250, 0.30);
  }}

  * {{ box-sizing: border-box; }}

  body {{
    margin: 0;
    padding: 0;
    font-family: var(--r-sans);
    color: var(--r-fg);
    font-size: 13.5px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}

  /* Standalone browser presentation (never applied inside T3 html_render iframe) */
  html.standalone {{
    background: var(--r-page-bg);
  }}
  html.standalone body {{
    background: var(--r-page-bg);
    padding: 28px 24px 64px;
  }}
  html.standalone .report {{
    max-width: 1100px;
    margin: 0 auto;
  }}

  .report {{
    display: flex;
    flex-direction: column;
    gap: 18px;
    width: 100%;
  }}

  /* ── Top Context Header ───────────────────────────────────────────────── */
  .hero {{
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .hero-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .eyebrow {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--r-muted);
    margin-bottom: 4px;
  }}
  .hero h1 {{
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.015em;
    line-height: 1.25;
  }}
  .hero-lead {{
    margin: 0;
    font-size: 13.5px;
    color: var(--r-muted);
    max-width: 78ch;
  }}
  .hero-lead strong {{
    color: var(--r-fg);
    font-weight: 600;
  }}
  .meta-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    font-family: var(--r-mono);
    font-size: 11.5px;
    color: var(--r-muted);
    padding-top: 2px;
  }}
  .meta-strip span b {{
    color: var(--r-fg);
    font-weight: 600;
  }}
  .theme-btn {{
    display: none;
    align-items: center;
    gap: 6px;
    padding: 6px 11px;
    border-radius: 7px;
    border: 1px solid var(--r-border);
    background: var(--r-surface);
    color: var(--r-fg);
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    font-family: var(--r-sans);
  }}
  html.standalone .theme-btn {{ display: inline-flex; }}
  .theme-btn:hover {{ border-color: var(--r-border-strong); }}

  /* ── KPI Row ──────────────────────────────────────────────────────────── */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  .kpi {{
    background: var(--r-surface);
    border: 1px solid var(--r-border);
    border-radius: var(--r-radius);
    padding: 13px 15px;
  }}
  .kpi-label {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--r-muted);
  }}
  .kpi-val {{
    font-size: 24px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    margin-top: 3px;
    line-height: 1.15;
  }}
  .kpi-sub {{
    font-size: 12px;
    color: var(--r-muted);
    margin-top: 3px;
  }}
  .val-ok {{ color: var(--r-ok-fg); }}
  .val-bad {{ color: var(--r-bad-fg); }}
  .val-silent {{ color: var(--r-silent-fg); }}

  /* ── Shared Section Surface ───────────────────────────────────────────── */
  .panel {{
    background: var(--r-surface);
    border: 1px solid var(--r-border);
    border-radius: var(--r-radius);
    padding: 16px 18px;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .panel-title {{
    margin: 0;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .panel-sub {{
    margin: 3px 0 0;
    font-size: 12.5px;
    color: var(--r-muted);
  }}
  .ladder-key {{
    font-size: 11.5px;
    color: var(--r-muted);
    font-family: var(--r-mono);
  }}

  /* ── 4 Atomic Verifiers Grid ──────────────────────────────────────────── */
  .vsum-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  .vsum-card {{
    background: var(--r-surface-2);
    border: 1px solid var(--r-border);
    border-radius: 8px;
    padding: 11px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .vsum-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }}
  .vsum-name {{
    font-weight: 700;
    font-size: 12.5px;
  }}
  .vsum-json {{
    font-family: var(--r-mono);
    font-size: 11px;
    color: var(--r-muted);
  }}
  .vsum-q {{
    margin: 0;
    font-size: 12px;
    color: var(--r-muted);
    line-height: 1.45;
    flex: 1;
  }}
  .vsum-foot {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    padding-top: 4px;
    border-top: 1px solid var(--r-border);
  }}
  .vsum-stat {{
    font-size: 11.5px;
    font-weight: 600;
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .vsum-stat-flag {{ color: var(--r-bad-fg); }}
  .vsum-stat-ok {{ color: var(--r-ok-fg); }}
  .vsum-id {{
    font-family: var(--r-mono);
    font-size: 10px;
    color: var(--r-muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}

  /* ── Taxonomy & Adaptation Plan (Calm Monochrome + Restrained Severity) ─ */
  .tax-table {{
    display: flex;
    flex-direction: column;
    border-top: 1px solid var(--r-border);
  }}
  .tax-row {{
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) 136px minmax(0, 1.35fr);
    gap: 16px;
    padding: 13px 10px;
    border-bottom: 1px solid var(--r-border);
    align-items: start;
    transition: background 0.12s ease;
    border-radius: 6px;
  }}
  .tax-clickable {{ cursor: pointer; }}
  .tax-clickable:hover {{ background: var(--r-surface-2); }}
  .tax-row.tax-active {{
    background: var(--r-surface-2);
    outline: 1.5px solid var(--r-border-strong);
  }}
  .tax-heading {{
    display: flex;
    align-items: center;
    gap: 7px;
    flex-wrap: wrap;
  }}
  .tax-name {{
    font-weight: 650;
    font-size: 13.5px;
    color: var(--r-fg);
  }}
  .tax-summary {{
    margin: 4px 0 0;
    font-size: 12.5px;
    color: var(--r-muted);
    line-height: 1.45;
  }}
  .tag-sev, .tag-neutral, .tag-ladder {{
    display: inline-block;
    padding: 1px 7px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.5;
    white-space: nowrap;
  }}
  .sev-high {{
    color: var(--r-bad-fg);
    background: var(--r-bad-bg);
    border: 1px solid var(--r-bad-bd);
  }}
  .sev-medium {{
    color: var(--r-warn-fg);
    background: var(--r-warn-bg);
    border: 1px solid var(--r-warn-bd);
  }}
  .sev-low {{
    color: var(--r-muted);
    background: var(--r-surface-inset);
    border: 1px solid var(--r-border);
  }}
  .tag-neutral {{
    color: var(--r-muted);
    background: transparent;
    border: 1px solid var(--r-border);
    font-weight: 500;
  }}
  .tag-ladder {{
    color: var(--r-fg);
    background: var(--r-surface-inset);
    border: 1px solid var(--r-border);
    font-family: var(--r-mono);
    font-size: 10.5px;
  }}
  .tax-col-freq {{
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding-top: 2px;
  }}
  .tax-count-line {{
    display: flex;
    align-items: baseline;
    gap: 5px;
  }}
  .tax-count {{
    font-size: 18px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    line-height: 1;
  }}
  .tax-unit {{
    font-size: 11.5px;
    color: var(--r-muted);
  }}
  .bar-track {{
    height: 6px;
    width: 100%;
    border-radius: 999px;
    background: var(--r-surface-inset);
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
    background: var(--r-bar);
  }}
  .tax-filter-hint {{
    font-size: 11px;
    color: var(--r-muted);
  }}
  .tax-clickable:hover .tax-filter-hint {{
    color: var(--r-fg);
  }}
  .tax-fix-head {{ margin-bottom: 4px; }}
  .tax-fix {{
    margin: 0;
    font-size: 12.5px;
    color: var(--r-muted);
    line-height: 1.48;
  }}

  /* ── Post Inspector Toolbar ───────────────────────────────────────────── */
  .toolbar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--r-border);
  }}
  .filter-tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .tab-btn {{
    padding: 5px 11px;
    border-radius: 7px;
    border: 1px solid var(--r-border);
    background: transparent;
    color: var(--r-muted);
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    font-family: var(--r-sans);
    transition: all 0.12s ease;
  }}
  .tab-btn:hover {{
    color: var(--r-fg);
    border-color: var(--r-border-strong);
  }}
  .tab-btn.active {{
    background: var(--r-surface-inset);
    color: var(--r-fg);
    border-color: var(--r-border-strong);
    font-weight: 600;
  }}
  .toolbar-right {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .active-tag-chip {{
    display: none;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    border-radius: 6px;
    background: var(--r-surface-inset);
    border: 1px solid var(--r-border-strong);
    font-size: 12px;
  }}
  .active-tag-chip.visible {{ display: inline-flex; }}
  .active-tag-chip button {{
    border: none;
    background: none;
    color: var(--r-muted);
    cursor: pointer;
    font-size: 13px;
    padding: 0 2px;
    line-height: 1;
  }}
  .active-tag-chip button:hover {{ color: var(--r-fg); }}
  .search-input {{
    padding: 6px 10px;
    border-radius: 7px;
    border: 1px solid var(--r-border);
    background: var(--r-surface-2);
    color: var(--r-fg);
    font-size: 12.5px;
    font-family: var(--r-sans);
    width: 210px;
  }}
  .search-input::placeholder {{ color: var(--r-muted); }}

  /* ── Post Inspection Cards ────────────────────────────────────────────── */
  .post-list {{
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .post-card {{
    display: grid;
    grid-template-columns: 270px minmax(0, 1fr);
    gap: 16px;
    padding: 15px;
    border: 1px solid var(--r-border);
    border-radius: var(--r-radius);
    background: var(--r-surface-2);
  }}
  .post-card[hidden] {{ display: none; }}
  .post-media {{
    display: flex;
    flex-direction: column;
    gap: 7px;
  }}
  .thumb-frame {{
    background: var(--r-surface);
    border: 1px solid var(--r-border);
    border-radius: 8px;
    overflow: hidden;
  }}
  .thumb-btn {{
    display: block;
    width: 100%;
    padding: 6px;
    border: none;
    background: transparent;
    cursor: zoom-in;
    position: relative;
    text-align: center;
  }}
  .thumb-img {{
    width: 100%;
    height: auto;
    max-height: 320px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
    border-radius: 4px;
  }}
  .thumb-zoom-hint {{
    display: inline-block;
    margin-top: 6px;
    font-size: 11px;
    color: var(--r-muted);
    font-family: var(--r-sans);
  }}
  .thumb-btn:hover .thumb-zoom-hint {{ color: var(--r-fg); }}
  .thumb-empty {{
    padding: 36px 12px;
    text-align: center;
    font-size: 12px;
    color: var(--r-muted);
  }}
  .media-meta {{
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 3px 10px;
    font-family: var(--r-mono);
    font-size: 11px;
    color: var(--r-muted);
  }}
  .media-meta span {{ white-space: nowrap; }}

  .post-content {{
    display: flex;
    flex-direction: column;
    gap: 11px;
    min-width: 0;
  }}
  .post-head {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .seq-id {{
    font-family: var(--r-mono);
    font-size: 12px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 5px;
    background: var(--r-surface-inset);
    border: 1px solid var(--r-border);
  }}
  .post-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  .badge-silent, .badge-fail, .badge-warn, .badge-pass, .tag-mistake, .tag-heur {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 11.5px;
    font-weight: 600;
    line-height: 1.45;
  }}
  .badge-silent {{
    color: var(--r-silent-fg);
    background: var(--r-silent-bg);
    border: 1px solid var(--r-silent-bd);
  }}
  .badge-fail {{
    color: var(--r-bad-fg);
    background: var(--r-bad-bg);
    border: 1px solid var(--r-bad-bd);
  }}
  .badge-warn {{
    color: var(--r-warn-fg);
    background: var(--r-warn-bg);
    border: 1px solid var(--r-warn-bd);
  }}
  .badge-pass {{
    color: var(--r-ok-fg);
    background: var(--r-ok-bg);
    border: 1px solid var(--r-ok-bd);
  }}
  .tag-mistake {{
    color: var(--r-fg);
    background: var(--r-surface);
    border: 1px solid var(--r-border-strong);
    font-weight: 500;
  }}
  .tag-heur {{
    color: var(--r-muted);
    background: var(--r-surface);
    border: 1px dashed var(--r-border-strong);
    font-weight: 500;
  }}

  /* Extracted Fields Box */
  .ext-box {{
    background: var(--r-surface);
    border: 1px solid var(--r-border);
    border-radius: 8px;
    padding: 11px 13px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .ext-title {{
    font-size: 14.5px;
    font-weight: 650;
    line-height: 1.35;
    word-break: break-word;
  }}
  .ext-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 16px;
    margin: 0;
    font-size: 12px;
  }}
  .ext-meta > div {{
    display: flex;
    align-items: baseline;
    gap: 5px;
    min-width: 0;
  }}
  .ext-meta dt {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--r-muted);
  }}
  .ext-meta dd {{
    margin: 0;
    color: var(--r-fg);
    font-family: var(--r-mono);
    font-size: 11.5px;
    word-break: break-all;
  }}
  .ext-link {{
    color: var(--r-fg);
    text-decoration: underline;
    text-underline-offset: 2px;
    text-decoration-color: var(--r-border-strong);
  }}
  .ext-link:hover {{ text-decoration-color: var(--r-fg); }}
  .val-missing {{
    color: var(--r-muted);
    font-style: italic;
  }}
  .ext-body {{
    padding-top: 7px;
    border-top: 1px solid var(--r-border);
  }}
  .ext-k {{
    display: block;
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--r-muted);
    margin-bottom: 3px;
  }}
  .ext-body-text {{
    margin: 0;
    font-size: 12.5px;
    line-height: 1.5;
    color: var(--r-fg);
    white-space: pre-wrap;
    word-break: break-word;
  }}

  /* 2x2 Verifier Verdicts */
  .verdict-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }}
  .verdict {{
    border-radius: 8px;
    padding: 9px 11px;
    border: 1px solid var(--r-border);
    background: var(--r-surface);
  }}
  .verdict.v-bad {{
    background: var(--r-bad-bg);
    border-color: var(--r-bad-bd);
  }}
  .verdict-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 2px 8px;
    margin-bottom: 4px;
  }}
  .verdict-name {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--r-muted);
    white-space: nowrap;
  }}
  .verdict-status {{
    font-size: 11.5px;
    font-weight: 650;
    white-space: nowrap;
  }}
  .v-ok .verdict-status {{ color: var(--r-ok-fg); }}
  .v-bad .verdict-status {{ color: var(--r-bad-fg); }}
  .verdict-reason {{
    margin: 0;
    font-size: 12px;
    line-height: 1.45;
    color: var(--r-muted);
    word-break: break-word;
  }}
  .v-bad .verdict-reason {{ color: var(--r-fg); }}

  /* Adaptation Plan Callout inside Card */
  .card-fix {{
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding: 9px 12px;
    border-radius: 8px;
    border-left: 3px solid var(--r-border-strong);
    background: var(--r-surface);
    font-size: 12.5px;
    color: var(--r-muted);
    line-height: 1.48;
  }}
  .card-fix strong {{ color: var(--r-fg); font-weight: 600; }}
  .card-fix-label {{
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--r-muted);
  }}

  /* Collapsible Anchor & Raw JSON */
  .raw-details {{
    font-size: 12px;
    color: var(--r-muted);
  }}
  .raw-details summary {{
    cursor: pointer;
    user-select: none;
    font-weight: 500;
    padding: 2px 0;
  }}
  .raw-details summary:hover {{ color: var(--r-fg); }}
  .anchor-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 8px;
    padding: 7px 10px;
    border-radius: 6px;
    background: var(--r-surface);
    border: 1px solid var(--r-border);
    flex-wrap: wrap;
  }}
  .anchor-uri {{
    font-family: var(--r-mono);
    font-size: 11px;
    color: var(--r-fg);
    word-break: break-all;
  }}
  .copy-btn {{
    padding: 3px 9px;
    border-radius: 5px;
    border: 1px solid var(--r-border);
    background: var(--r-surface-2);
    color: var(--r-fg);
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    font-family: var(--r-sans);
  }}
  .copy-btn:hover {{ border-color: var(--r-border-strong); }}
  .raw-json {{
    margin: 8px 0 0;
    padding: 10px 12px;
    border-radius: 6px;
    background: var(--r-surface);
    border: 1px solid var(--r-border);
    font-family: var(--r-mono);
    font-size: 11px;
    line-height: 1.45;
    color: var(--r-fg);
    overflow-x: auto;
    max-height: 260px;
  }}

  .empty {{
    padding: 24px 16px;
    text-align: center;
    color: var(--r-muted);
    font-size: 13px;
  }}
  #noMatches {{ display: none; }}

  /* ── Lightbox Modal ───────────────────────────────────────────────────── */
  .lightbox {{
    position: fixed;
    inset: 0;
    z-index: 9999;
    background: rgba(10, 12, 16, 0.82);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox-inner {{
    background: var(--r-surface);
    border: 1px solid var(--r-border-strong);
    border-radius: 12px;
    max-width: 92%;
    max-height: 760px;
    width: 820px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.45);
  }}
  .lightbox-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--r-border);
  }}
  .lightbox-title {{
    font-weight: 650;
    font-size: 13.5px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .lightbox-close {{
    border: 1px solid var(--r-border);
    background: var(--r-surface-2);
    color: var(--r-fg);
    border-radius: 6px;
    padding: 4px 10px;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
  }}
  .lightbox-body {{
    padding: 16px;
    overflow: auto;
    display: flex;
    flex-direction: column;
    gap: 12px;
    align-items: center;
  }}
  .lightbox-body img {{
    max-width: 100%;
    max-height: 560px;
    object-fit: contain;
    border-radius: 6px;
    border: 1px solid var(--r-border);
  }}
  .lightbox-caption {{
    width: 100%;
    font-size: 12.5px;
    color: var(--r-muted);
    line-height: 1.5;
  }}

  /* ── Responsive Breakpoints (Works in 728px T3 iframe AND mobile) ─────── */
  @media (max-width: 860px) {{
    .vsum-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .tax-row {{ grid-template-columns: minmax(0, 1fr); gap: 8px; }}
    .post-card {{ grid-template-columns: 210px minmax(0, 1fr); }}
  }}
  @media (max-width: 640px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .vsum-grid {{ grid-template-columns: 1fr; }}
    .post-card {{ grid-template-columns: 1fr; }}
    .verdict-grid {{ grid-template-columns: 1fr; }}
    .search-input {{ width: 100%; }}
  }}
</style>
</head>
<body>
<main class="report">
  <section class="hero">
    <div class="hero-top">
      <div>
        <div class="eyebrow">Vii Visual Assistant · Level 2 Atomic Verification</div>
        <h1>Extraction Audit — {short_branch}</h1>
      </div>
      <button type="button" class="theme-btn" id="themeToggle" aria-label="Toggle light or dark theme">Switch theme</button>
    </div>
    <p class="hero-lead">
      Every post crop extracted by <strong>{rmodel}</strong> under policy <strong>{policy}</strong> was re-checked with
      <strong>{num_checks} independent binary VLM questions</strong> sharing a single visual KV-cache checkpoint per crop
      (<strong>{kv_hits}/{kv_att}</strong> hits · {kv_pct}%). Items flagged visually here even though the older text-only
      audit passed them are marked as <strong>Silent misses</strong>.
    </p>
    <div class="meta-strip">
      <span>branch: <b>{branch}</b></span>
      <span>verifier: <b>{vmodel}</b></span>
      <span>runtime: <b>{elapsed}s</b></span>
    </div>
  </section>

  <section class="kpi-grid" aria-label="Summary metrics">
    <div class="kpi">
      <div class="kpi-label">Posts Verified</div>
      <div class="kpi-val">{total}</div>
      <div class="kpi-sub">{num_checks} binary checks per crop</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Passed All {num_checks} Checks</div>
      <div class="kpi-val val-ok">{clean_pct}%</div>
      <div class="kpi-sub">{clean} of {total} posts clean</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Flagged by VLM</div>
      <div class="kpi-val val-bad">{flagged}</div>
      <div class="kpi-sub">posts needing review</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Silent Misses Caught</div>
      <div class="kpi-val val-silent">{silent}</div>
      <div class="kpi-sub">missed by legacy text audit</div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <h2 class="panel-title">The {num_checks} Atomic Verifiers</h2>
        <p class="panel-sub">Each check asks one narrow yes/no question against the same cached image crop so 4B reliability stays high.</p>
      </div>
    </div>
    <div class="vsum-grid">
      {''.join(verifier_cards_html)}
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <h2 class="panel-title">Mistake Taxonomy &amp; Adaptation Plan</h2>
        <p class="panel-sub">Click any post-level pattern to filter the visual inspector below. Sorted by frequency.</p>
      </div>
      <span class="ladder-key">L1 General Context · L2 Atomic Verifier · L3 Per-Task LoRA · L4 Task Hint</span>
    </div>
    <div class="tax-table" id="taxTable">
      {''.join(tax_rows_html)}
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <h2 class="panel-title">Post-by-Post Visual Inspector</h2>
        <p class="panel-sub">Uncropped screenshots alongside extracted fields and verifier reasoning. Click any screenshot to inspect full-size.</p>
      </div>
    </div>

    <div class="toolbar">
      <div class="filter-tabs" role="tablist" aria-label="Filter posts">
        <button type="button" class="tab-btn{' active' if default_filter == 'vlm_flagged' else ''}" data-filter="vlm_flagged">VLM-Flagged ({vlm_flagged_n})</button>
        <button type="button" class="tab-btn" data-filter="silent">Silent Misses ({silent_n})</button>
        <button type="button" class="tab-btn" data-filter="heur_only">Heuristic-Only ({heur_only_n})</button>
        <button type="button" class="tab-btn" data-filter="clean">Clean Passed ({clean_n})</button>
        <button type="button" class="tab-btn{' active' if default_filter == 'all' else ''}" data-filter="all">All ({total})</button>
      </div>
      <div class="toolbar-right">
        <span class="active-tag-chip" id="activeTagChip">
          <span id="activeTagLabel"></span>
          <button type="button" id="clearTagBtn" aria-label="Clear tag filter">×</button>
        </span>
        <input type="search" class="search-input" id="searchInput" placeholder="Filter seq, title, author…" aria-label="Filter posts" />
      </div>
    </div>

    <div class="post-list" id="postList">
      {''.join(cards_html)}
      <div class="empty" id="noMatches">No posts match the current filter.</div>
    </div>
  </section>
</main>

<div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="Screenshot zoom view">
  <div class="lightbox-inner">
    <div class="lightbox-head">
      <span class="lightbox-title" id="lbTitle"></span>
      <button type="button" class="lightbox-close" id="lbClose">Close (Esc)</button>
    </div>
    <div class="lightbox-body">
      <img id="lbImg" alt="Zoomed post crop" />
      <div class="lightbox-caption" id="lbCaption"></div>
    </div>
  </div>
</div>

<script>
(function() {{
  // Detect standalone viewing vs embedded T3 html_render iframe
  try {{
    if (window.self === window.top) {{
      document.documentElement.classList.add('standalone');
    }}
  }} catch (_) {{}}

  const themeBtn = document.getElementById('themeToggle');
  if (themeBtn) {{
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const syncLabel = () => {{
      const cur = document.documentElement.getAttribute('data-theme') || (mq.matches ? 'dark' : 'light');
      themeBtn.textContent = cur === 'dark' ? 'Light theme' : 'Dark theme';
    }};
    syncLabel();
    themeBtn.addEventListener('click', () => {{
      const cur = document.documentElement.getAttribute('data-theme') || (mq.matches ? 'dark' : 'light');
      document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
      syncLabel();
    }});
  }}

  const cards = Array.from(document.querySelectorAll('.post-card'));
  const tabs = Array.from(document.querySelectorAll('.tab-btn'));
  const taxRows = Array.from(document.querySelectorAll('.tax-row[data-filterable="1"]'));
  const searchInput = document.getElementById('searchInput');
  const activeTagChip = document.getElementById('activeTagChip');
  const activeTagLabel = document.getElementById('activeTagLabel');
  const clearTagBtn = document.getElementById('clearTagBtn');
  const noMatches = document.getElementById('noMatches');

  let currentFilter = '{default_filter}';
  let currentTag = '';
  let currentQuery = '';

  function applyFilters() {{
    let shown = 0;
    for (const card of cards) {{
      const cat = card.dataset.category || '';
      const isSilent = card.dataset.silent === '1';
      const tags = (card.dataset.tags || '').split(',').filter(Boolean);
      const hay = card.dataset.search || '';

      let matchTab = true;
      if (currentTag) {{
        matchTab = tags.includes(currentTag);
      }} else if (currentFilter === 'vlm_flagged') {{
        matchTab = cat === 'vlm_flagged';
      }} else if (currentFilter === 'silent') {{
        matchTab = isSilent;
      }} else if (currentFilter === 'heur_only') {{
        matchTab = cat === 'heur_only';
      }} else if (currentFilter === 'clean') {{
        matchTab = cat === 'clean';
      }}

      const matchQuery = !currentQuery || hay.includes(currentQuery);
      const visible = matchTab && matchQuery;
      card.hidden = !visible;
      if (visible) shown += 1;
    }}
    if (noMatches) noMatches.style.display = shown === 0 ? 'block' : 'none';

    for (const tb of tabs) {{
      tb.classList.toggle('active', !currentTag && tb.dataset.filter === currentFilter);
    }}
    for (const row of taxRows) {{
      row.classList.toggle('tax-active', currentTag === row.dataset.taxTag);
    }}
    if (activeTagChip && activeTagLabel) {{
      activeTagChip.classList.toggle('visible', Boolean(currentTag));
      activeTagLabel.textContent = currentTag ? 'Pattern: ' + currentTag : '';
    }}
  }}

  for (const tb of tabs) {{
    tb.addEventListener('click', () => {{
      currentTag = '';
      currentFilter = tb.dataset.filter || 'all';
      applyFilters();
    }});
  }}

  for (const row of taxRows) {{
    const toggleTag = () => {{
      const tag = row.dataset.taxTag || '';
      currentTag = currentTag === tag ? '' : tag;
      applyFilters();
      if (currentTag) {{
        document.getElementById('postList')?.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
      }}
    }};
    row.addEventListener('click', toggleTag);
    row.addEventListener('keydown', (e) => {{
      if (e.key === 'Enter' || e.key === ' ') {{ e.preventDefault(); toggleTag(); }}
    }});
  }}

  if (clearTagBtn) {{
    clearTagBtn.addEventListener('click', () => {{
      currentTag = '';
      applyFilters();
    }});
  }}

  if (searchInput) {{
    searchInput.addEventListener('input', () => {{
      currentQuery = searchInput.value.trim().toLowerCase();
      applyFilters();
    }});
  }}

  // Copy trajectory URI buttons
  for (const btn of document.querySelectorAll('.copy-btn')) {{
    btn.addEventListener('click', () => {{
      const text = btn.getAttribute('data-copy') || '';
      if (!text || !navigator.clipboard) return;
      navigator.clipboard.writeText(text).then(() => {{
        const prev = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(() => {{ btn.textContent = prev; }}, 1200);
      }}).catch(() => {{}});
    }});
  }}

  // Screenshot lightbox
  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lbImg');
  const lbTitle = document.getElementById('lbTitle');
  const lbCaption = document.getElementById('lbCaption');
  const lbClose = document.getElementById('lbClose');

  function closeLb() {{ lb && lb.classList.remove('open'); }}
  for (const btn of document.querySelectorAll('.thumb-btn')) {{
    btn.addEventListener('click', () => {{
      const card = btn.closest('.post-card');
      const img = btn.querySelector('img');
      if (!card || !img || !lb || !lbImg || !lbTitle || !lbCaption) return;
      lbImg.src = img.src;
      const seq = card.dataset.seq || '';
      const title = card.querySelector('.ext-title')?.textContent?.trim() || '';
      const badVerdicts = Array.from(card.querySelectorAll('.verdict.v-bad')).map((v) => {{
        const n = v.querySelector('.verdict-name')?.textContent?.trim() || '';
        const r = v.querySelector('.verdict-reason')?.textContent?.trim() || '';
        return n + ': ' + r;
      }});
      lbTitle.textContent = 'seq ' + seq + (title ? ' — ' + title : '');
      lbCaption.textContent = badVerdicts.length ? badVerdicts.join('  ·  ') : 'All atomic VLM checks passed on this crop.';
      lb.classList.add('open');
    }});
  }}
  if (lbClose) lbClose.addEventListener('click', closeLb);
  if (lb) lb.addEventListener('click', (e) => {{ if (e.target === lb) closeLb(); }});
  document.addEventListener('keydown', (e) => {{ if (e.key === 'Escape') closeLb(); }});
}})();
</script>
</body>
</html>
"""

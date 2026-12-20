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
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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

MISTAKE_CATALOG: dict[str, dict[str, str]] = {
    "missed_ad": {
        "label": "Missed Ad / Sponsored Card",
        "severity": "high",
        "ladder_level": "Level 2 -> Level 1",
        "fix_approach": "Promote CTA/domain-bar ad cues into extract_post (L1) or gate with verify_ad_cues (L2).",
    },
    "headerless_clipped_top": {
        "label": "Headerless / Clipped-Top Tail",
        "severity": "high",
        "ladder_level": "Level 1 + Level 2",
        "fix_approach": "Tighten clipped_top framing in detect/planner (L1) and reject headerless crops via verify_post_header (L2).",
    },
    "graphic_text_as_title": {
        "label": "Embedded Graphic Text Read as Title",
        "severity": "high",
        "ladder_level": "Level 1 -> Level 3",
        "fix_approach": "Clarify real headline vs. inner graphic text (L1); escalate to OPSD LoRA (L3) if persistent.",
    },
    "missing_body": {
        "label": "Omitted Visible Body Paragraph",
        "severity": "medium",
        "ladder_level": "Level 1 -> Level 3",
        "fix_approach": "Reinforce body transcription below headline (L1) or distill recall via OPSD LoRA (L3).",
    },
    "wrong_or_hallucinated": {
        "label": "Author / Title Mismatch or Hallucination",
        "severity": "high",
        "ladder_level": "Level 1 -> Level 3",
        "fix_approach": "Replay with strict literal-OCR hint; distill into LoRA (L3) if base model keeps misreading.",
    },
    "false_ad_flag": {
        "label": "Organic Post Marked as Ad",
        "severity": "medium",
        "ladder_level": "Level 1",
        "fix_approach": "Tighten ad cue criteria so organic posts mentioning brands/products stay is_ad=false.",
    },
    "missing_post_url": {
        "label": "Missing Post Link",
        "severity": "medium",
        "ladder_level": "Assistive I/O + L1",
        "fix_approach": "Check upstream clipped_top or title_bbox placement; hover probe prefers /comments/ permalinks.",
    },
    "malformed_json": {
        "label": "Malformed JSON Output",
        "severity": "medium",
        "ladder_level": "Level 1",
        "fix_approach": "Enforce compact single-line JSON (v0007) and verify bracket balance.",
    },
    "promoted_ad_extracted": {
        "label": "Ad Label Leaked into Timestamp",
        "severity": "low",
        "ladder_level": "Level 1",
        "fix_approach": "Keep timestamp_text empty on ads (already normalized by parser; reinforce in prompt).",
    },
    "ocr_subreddit_prefix_glitch": {
        "label": "Subreddit Prefix OCR Glitch (t/ or /r/)",
        "severity": "low",
        "ladder_level": "Level 3 / L1",
        "fix_approach": "Test privileged prefix hint; register for OPSD LoRA if base VLM repeats glitch.",
    },
    "verifier_parse_error": {
        "label": "Verifier Parse Failure",
        "severity": "high",
        "ladder_level": "Level 2 (Meta)",
        "fix_approach": "Simplify verifier prompt/schema until atomic verifier itself runs at 100% parse & accuracy.",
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
    img: Image.Image, max_width: int = 340, max_height: int = 240
) -> str:
    thumb = img.copy()
    thumb.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=78, optimize=True)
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
            body_text=repr(str(extracted.get("body_text", ""))[:220]),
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
            "body_text": str(extracted.get("body_text", ""))[:180],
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
                "severity": "medium",
                "ladder_level": "Level 1",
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
    return {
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


# ── Aggregated Visual HTML Report (T3 html_render + Standalone Ready) ───────


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def render_verification_report_html(report: dict[str, Any]) -> str:
    """Render a compact, theme-aware, fast-to-perceive HTML mistake report."""
    branch = _esc(report.get("branch", ""))
    vmodel = _esc(report.get("verifier_model", ""))
    policy = _esc(report.get("policy_version", ""))
    total = int(report.get("posts_verified", 0))
    clean = int(report.get("posts_clean_vlm", 0))
    flagged = int(report.get("posts_with_vlm_mistakes", 0))
    silent = int(report.get("silent_misses_caught", 0))
    clean_pct = round(float(report.get("vlm_clean_rate", 1.0)) * 100.0, 1)
    kv_hits = int(report.get("kv_hits", 0))
    kv_att = int(report.get("kv_attempts", 0))
    elapsed = report.get("elapsed_s", 0.0)

    taxonomy: list[dict[str, Any]] = list(report.get("mistake_taxonomy") or [])
    max_cnt = max((int(t.get("count", 0)) for t in taxonomy), default=1)

    # Taxonomy bar rows
    tax_rows_html: list[str] = []
    for item in taxonomy:
        cnt = int(item.get("count", 0))
        pct_w = max(8, round((cnt / max(1, max_cnt)) * 100))
        sev = str(item.get("severity", "medium"))
        src = str(item.get("source", "vlm_verifier"))
        sev_cls = (
            "sev-high"
            if sev == "high"
            else ("sev-med" if sev == "medium" else "sev-low")
        )
        src_badge = "VLM" if src == "vlm_verifier" else "Audit"
        tax_rows_html.append(f"""
            <div class="tax-row">
              <div class="tax-top">
                <div class="tax-title">
                  <span class="dot {sev_cls}"></span>
                  <strong>{_esc(item.get('label'))}</strong>
                  <span class="pill pill-muted">{src_badge}</span>
                  <span class="pill pill-info">{_esc(item.get('ladder_level'))}</span>
                </div>
                <span class="tax-count">{cnt}</span>
              </div>
              <div class="bar-track"><div class="bar-fill {sev_cls}" style="width:{pct_w}%"></div></div>
              <div class="tax-fix">{_esc(item.get('fix_approach'))}</div>
            </div>
            """)

    if not tax_rows_html:
        tax_rows_html.append(
            '<div class="empty">Zero mistakes detected across all verifiers.</div>'
        )

    # Split visual filmstrip: VLM-flagged mistakes get full visual thumbnail cards;
    # heuristic-only rows (where all 3 VLM verifiers passed) render as a compact strip.
    results = list(report.get("results") or [])
    vlm_flagged_posts = [r for r in results if r.get("mistakes")]
    heuristic_only_posts = [
        r for r in results if not r.get("mistakes") and r.get("heuristic_anomalies")
    ]
    vlm_flagged_posts.sort(
        key=lambda r: (
            0 if r.get("caught_silently") else 1,
            -len(r.get("mistakes") or []),
            int(r.get("seq", 0)),
        )
    )

    cards_html: list[str] = []
    for r in vlm_flagged_posts:
        seq = int(r.get("seq", 0))
        ext = r.get("extracted") or {}
        ver = r.get("verifiers") or {}
        vh = (ver.get("verify_post_header") or {}).get("parsed") or {}
        va = (ver.get("verify_ad_cues") or {}).get("parsed") or {}
        vhl = (ver.get("verify_title_is_card_headline") or {}).get("parsed") or {}
        vbd = (ver.get("verify_body_not_omitted") or {}).get("parsed") or {}
        # Backwards compat if rendering an older JSON report that used verify_extraction_fidelity
        vf_legacy = (ver.get("verify_extraction_fidelity") or {}).get("parsed") or {}

        tags = list(r.get("mistakes") or []) + [
            t
            for t in (r.get("heuristic_anomalies") or [])
            if t not in (r.get("mistakes") or [])
        ]
        tag_pills = "".join(
            f'<span class="pill {"pill-danger" if t in (r.get("mistakes") or []) else "pill-warn"}">{_esc(t)}</span>'
            for t in tags
        )
        silent_pill = (
            '<span class="pill pill-silent">Silent miss caught by VLM</span>'
            if r.get("caught_silently")
            else ""
        )

        thumb_b64 = r.get("thumbnail_b64") or ""
        thumb_html = (
            f'<img class="thumb" src="data:image/jpeg;base64,{thumb_b64}" alt="seq {seq} crop" />'
            if thumb_b64
            else '<div class="thumb-placeholder">No crop</div>'
        )

        h_ok = vh.get("has_header") is True
        a_is_ad = va.get("is_ad") is True
        a_match = a_is_ad == bool(ext.get("is_ad", False))
        hl_ok = (
            vhl.get("is_card_headline") is not False
            if vhl
            else vf_legacy.get("matches") is not False
        )
        hl_label = (
            "✓ card"
            if hl_ok
            else f"✗ {vhl.get('source_location') or vf_legacy.get('error_kind') or 'graphic'}"
        )
        bd_ok = vbd.get("body_omitted") is not True
        bd_label = "✓ complete" if bd_ok else "✗ omitted"

        ad_cues_str = ", ".join(va.get("cues") or [])
        ad_note = f"{'AD' if a_is_ad else 'Organic'}" + (
            f" ({ad_cues_str})" if ad_cues_str else ""
        )
        title_txt = str(ext.get("title") or ext.get("body_text") or "(empty)")[:84]
        author_txt = str(ext.get("author") or "(none)")[:36]

        cards_html.append(f"""
            <div class="m-card">
              <div class="m-thumb-wrap">{thumb_html}</div>
              <div class="m-body">
                <div class="m-head">
                  <span class="seq-badge">seq {seq}</span>
                  {silent_pill}
                  {tag_pills}
                </div>
                <div class="m-extracted">
                  <strong>{_esc(title_txt)}</strong>
                  <span class="meta">author={_esc(author_txt)} · is_ad={str(bool(ext.get('is_ad'))).lower()}</span>
                </div>
                <div class="v-grid">
                  <div class="v-chip {'v-pass' if h_ok else 'v-fail'}">
                    <span class="v-k">Header</span>
                    <span class="v-v">{'✓ visible' if h_ok else '✗ clipped'}</span>
                  </div>
                  <div class="v-chip {'v-pass' if a_match else 'v-fail'}">
                    <span class="v-k">Ad Cues</span>
                    <span class="v-v">{'✓ ' if a_match else '✗ '}{_esc(ad_note[:30])}</span>
                  </div>
                  <div class="v-chip {'v-pass' if hl_ok else 'v-fail'}">
                    <span class="v-k">Headline</span>
                    <span class="v-v">{_esc(hl_label)}</span>
                  </div>
                  <div class="v-chip {'v-pass' if bd_ok else 'v-fail'}">
                    <span class="v-k">Body</span>
                    <span class="v-v">{_esc(bd_label)}</span>
                  </div>
                </div>
              </div>
            </div>
            """)

    if not cards_html:
        cards_html.append(
            '<div class="empty">All verified posts passed every atomic VLM check.</div>'
        )

    heur_rows_html: list[str] = []
    for r in heuristic_only_posts:
        seq = int(r.get("seq", 0))
        ext = r.get("extracted") or {}
        pills = "".join(
            f'<span class="pill pill-warn">{_esc(t)}</span>'
            for t in (r.get("heuristic_anomalies") or [])
        )
        t_txt = str(ext.get("title") or "(empty)")[:62]
        a_txt = str(ext.get("author") or "(none)")[:28]
        heur_rows_html.append(
            f'<div class="h-row"><span class="seq-badge">seq {seq}</span>{pills}<span class="h-title">{_esc(t_txt)}</span><span class="h-author">{_esc(a_txt)}</span></div>'
        )
    heur_section = (
        f"""
        <div class="section">
          <div class="section-title">
            <span>Heuristic-Only Flags ({len(heuristic_only_posts)} posts — all 3 VLM checks passed)</span>
          </div>
          <div class="h-list">{''.join(heur_rows_html)}</div>
        </div>
        """
        if heur_rows_html
        else ""
    )

    # Verifier reliability strip
    pstats = report.get("verifier_parse_stats") or {}
    p_chips = "".join(
        f'<span class="pill pill-muted">{_esc(k.replace("verify_", ""))}: {v.get("ok", 0)}/{v.get("total", 0)} JSON</span>'
        for k, v in pstats.items()
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VLM Atomic Verification Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #e5e7eb);
    font-size: 13px;
    line-height: 1.4;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 14px; width: 100%; }}
  .header-meta {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    font-size: 11.5px; color: var(--muted-foreground, #9ca3af);
    font-family: var(--font-mono, ui-monospace, monospace);
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px;
  }}
  @media (max-width: 540px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .m-card {{ flex-direction: column; }}
    .m-thumb-wrap {{ width: 100% !important; }}
  }}
  .kpi {{
    background: var(--card, rgba(255,255,255,0.04));
    border: 1px solid var(--border, rgba(255,255,255,0.1));
    border-radius: var(--radius, 8px);
    padding: 10px 12px;
  }}
  .kpi-label {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 2px; }}
  .kpi-sub {{ font-size: 11px; color: var(--muted-foreground, #9ca3af); }}
  .c-ok {{ color: var(--success, #22c55e); }}
  .c-bad {{ color: var(--destructive, #ef4444); }}
  .c-warn {{ color: var(--warning, #f59e0b); }}
  .c-info {{ color: var(--info, #38bdf8); }}
  .section {{
    background: var(--card, rgba(255,255,255,0.03));
    border: 1px solid var(--border, rgba(255,255,255,0.1));
    border-radius: var(--radius, 8px);
    padding: 14px 16px;
  }}
  .section-title {{
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--muted-foreground, #9ca3af); margin: 0 0 10px 0;
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }}
  .tax-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .tax-row {{ display: flex; flex-direction: column; gap: 4px; }}
  .tax-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .tax-title {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .tax-count {{ font-weight: 700; font-family: var(--font-mono, monospace); font-size: 13px; }}
  .tax-fix {{ font-size: 11.5px; color: var(--muted-foreground, #9ca3af); }}
  .bar-track {{
    height: 6px; width: 100%; border-radius: 999px;
    background: var(--secondary, rgba(255,255,255,0.08)); overflow: hidden;
  }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 999px; display: inline-block; }}
  .sev-high {{ background: var(--destructive, #ef4444); }}
  .sev-med {{ background: var(--warning, #f59e0b); }}
  .sev-low {{ background: var(--info, #38bdf8); }}
  .pill {{
    display: inline-block; padding: 1px 6px; border-radius: 999px;
    font-size: 10.5px; font-weight: 600; line-height: 1.5; white-space: nowrap;
  }}
  .pill-muted {{ background: var(--secondary, rgba(255,255,255,0.08)); color: var(--muted-foreground, #9ca3af); }}
  .pill-info {{ background: rgba(56,189,248,0.14); color: var(--info, #38bdf8); }}
  .pill-danger {{ background: var(--destructive-surface, rgba(239,68,68,0.16)); color: var(--destructive, #ef4444); }}
  .pill-warn {{ background: var(--warning-surface, rgba(245,158,11,0.16)); color: var(--warning, #f59e0b); }}
  .pill-silent {{ background: rgba(168,85,247,0.22); color: #c084fc; }}
  .cards {{ display: flex; flex-direction: column; gap: 10px; }}
  .m-card {{
    display: flex; gap: 12px; padding: 10px;
    border: 1px solid var(--border, rgba(255,255,255,0.1));
    border-radius: var(--radius, 8px);
    background: var(--popover, rgba(255,255,255,0.02));
  }}
  .m-thumb-wrap {{ width: 155px; flex-shrink: 0; }}
  .thumb {{
    width: 100%; height: auto; max-height: 112px; object-fit: cover; object-position: top;
    border-radius: 6px; border: 1px solid var(--border, rgba(255,255,255,0.12)); display: block;
  }}
  .h-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .h-row {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 12px; }}
  .h-title {{ font-weight: 500; }}
  .h-author {{ color: var(--muted-foreground, #9ca3af); font-family: var(--font-mono, monospace); font-size: 11px; margin-left: auto; }}
  .thumb-placeholder {{
    width: 100%; height: 96px; display: flex; align-items: center; justify-content: center;
    background: var(--secondary, rgba(255,255,255,0.06)); border-radius: 6px; font-size: 11px;
    color: var(--muted-foreground, #9ca3af);
  }}
  .m-body {{ flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }}
  .m-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }}
  .seq-badge {{
    font-family: var(--font-mono, monospace); font-size: 11px; font-weight: 700;
    padding: 1px 6px; border-radius: 4px; background: var(--secondary, rgba(255,255,255,0.1));
  }}
  .m-extracted {{ font-size: 12px; word-break: break-word; }}
  .m-extracted .k {{ color: var(--muted-foreground, #9ca3af); margin-right: 4px; }}
  .m-extracted .meta {{ display: block; font-size: 11px; color: var(--muted-foreground, #9ca3af); font-family: var(--font-mono, monospace); }}
  .v-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; }}
  .v-chip {{
    border-radius: 6px; padding: 4px 7px; font-size: 11px; border: 1px solid transparent;
    display: flex; flex-direction: column; gap: 1px; min-width: 0;
  }}
  .v-pass {{ background: rgba(34,197,94,0.10); border-color: rgba(34,197,94,0.25); }}
  .v-fail {{ background: var(--destructive-surface, rgba(239,68,68,0.13)); border-color: rgba(239,68,68,0.32); }}
  .v-k {{ font-size: 10px; text-transform: uppercase; color: var(--muted-foreground, #9ca3af); }}
  .v-v {{ font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .m-reasons {{ font-size: 11.5px; color: var(--muted-foreground, #9ca3af); }}
  .m-fix {{ display: flex; align-items: flex-start; gap: 6px; font-size: 11.5px; }}
  .empty {{ padding: 12px; text-align: center; color: var(--muted-foreground, #9ca3af); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header-meta">
    <span>branch: {branch}</span><span>·</span>
    <span>verifier: {vmodel}</span><span>·</span>
    <span>policy: {policy}</span><span>·</span>
    <span>KV hits: {kv_hits}/{kv_att}</span><span>·</span>
    <span>{elapsed}s</span>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Posts Verified</div>
      <div class="kpi-val">{total}</div>
      <div class="kpi-sub">4 binary checks / post</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">VLM Clean Rate</div>
      <div class="kpi-val c-ok">{clean_pct}%</div>
      <div class="kpi-sub">{clean}/{total} passed all 4</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Flagged by VLM</div>
      <div class="kpi-val c-bad">{flagged}</div>
      <div class="kpi-sub">posts with disagreements</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Silent Misses Caught</div>
      <div class="kpi-val c-warn">{silent}</div>
      <div class="kpi-sub">missed by old text audit</div>
    </div>
  </div>

  <div class="section">
    <div class="section-title">
      <span>Aggregated Mistake Taxonomy &amp; Fix Approach</span>
      <span>{p_chips}</span>
    </div>
    <div class="tax-list">
      {''.join(tax_rows_html)}
    </div>
  </div>

  <div class="section">
    <div class="section-title">
      <span>Visual Mistake Filmstrip ({len(vlm_flagged_posts)} VLM-flagged / {total} posts)</span>
      <span class="pill pill-muted">sorted: silent VLM catches first</span>
    </div>
    <div class="cards">
      {''.join(cards_html)}
    </div>
  </div>
  {heur_section}
</div>
</body>
</html>
"""

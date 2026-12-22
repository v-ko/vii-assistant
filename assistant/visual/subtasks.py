"""Abstract subtask contracts, trajectory units, anomaly detectors, and reference scorers.

Every model-backed step in Vii's visual pipeline is defined uniformly by a
``SubtaskSpec`` so live execution, post-run auditing, real-time blocking
supervision, privileged counterfactual replay, and regression validation share
one single contract.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from assistant.visual.models import (
    PageState,
    is_ad_label_text,
    normalize_for_key,
    parse_vote_count,
)

# ── Default Prompt Templates (v0001_baseline) ───────────────────────────────

SHARED_VISUAL_SYSTEM_PROMPT = (
    "You are Vii, an assistive visual GUI reader operating strictly on screenshots. "
    "Always reply with valid JSON only (no markdown fences, no commentary outside JSON). "
    "All bounding boxes use [x1, y1, x2, y2] normalized integers on a 0..1000 grid "
    "where (0,0) is top-left and (1000,1000) is bottom-right."
)

STATE_GATE_QUESTION = (
    "Classify the current browser screenshot into EXACTLY ONE state:\n"
    '- "feed_ready": social posts, feed items, or notification items are clearly visible\n'
    '- "modal_popup": a dismissible cookie banner or overlay modal blocks the feed\n'
    '- "loading": loading spinner, skeleton placeholders, or blank loading screen\n'
    '- "login_required": sign-in or login form asking for password/credentials\n'
    '- "captcha_or_bot_check": CAPTCHA, human verification, puzzle, "verify you are human", '
    '"unusual activity", or bot-detection challenge\n'
    '- "network_error": connection error, 404/500 error, or "something went wrong"\n'
    '- "end_of_feed": explicit "You are all caught up" / "No more posts" banner\n'
    '- "unknown": anything else unclear\n'
    'Reply JSON: {"state": "...", "confidence": 0.0..1.0, "reason": "short explanation", '
    '"suggested_action_bbox": [x1,y1,x2,y2] or null}'
)

DETECT_POSTS_QUESTION = (
    "Identify every visible social post / feed card in the main full-width feed column (top to bottom), "
    "INCLUDING Promoted/Sponsored/Ad cards (so downstream extraction marks is_ad=true). "
    "Exclude navigation headers, sidebars, multi-column side-by-side carousel strips, and comment input boxes. "
    "For each post return its full bounding box [x1,y1,x2,y2] (0-1000 grid), completeness:\n"
    '- "complete": BOTH the top author/subreddit header AND the bottom edge/action bar are fully visible\n'
    '- "clipped_top": the author/title header is scrolled off above the top bar (only body, chart, or footer remains)\n'
    '- "clipped_bottom": the author/title header is visible, but the bottom of the post or image is cut off at the bottom edge\n'
    "Also include any inner embedded photo/chart bounding boxes (excluding header/title/footer) and a 3-6 word hint.\n"
    'Reply JSON: {"posts": [{"bbox": [x1,y1,x2,y2], "completeness": "complete", '
    '"media_bboxes": [[x1,y1,x2,y2]], "hint": "..."}]}'
)

EXTRACT_POST_QUESTION = (
    "This image is a close-up crop of ONE social post. Transcribe ONLY text literally visible in the image; "
    'leave any missing field as empty string "" and NEVER repeat prompt instructions or write your own name as author. '
    'Set "is_ad" to true if the card shows a Promoted, Sponsored, or Ad label (do NOT put "Ad" in timestamp_text). '
    'Put the bold headline directly under the author/timestamp row in "title" (not "body_text"), and leave "body_text" '
    "empty if there is no separate body paragraph below it. "
    'Put the visible post age/date in "timestamp_text" (e.g. "5 hr. ago") and the visible upvote/score number near the '
    'vote arrows in "vote_count" (e.g. "1.2k", "42", or "" if hidden/Vote). '
    "Also return title_bbox [x1,y1,x2,y2] (0-1000 relative to THIS crop) around the clickable post title "
    "(or timestamp link if there is no title), and media_bboxes around ONLY inner embedded photos, charts, "
    "or videos — exclude the author header, post title, and upvote/comment footer.\n"
    'Reply JSON: {"is_ad": false, "author": "", "timestamp_text": "", "vote_count": "", "title": "", '
    '"body_text": "", "title_bbox": [x1,y1,x2,y2] or null, "media_bboxes": []}'
)

LOCATE_ELEMENT_TEMPLATE = (
    "Locate the UI element matching: {target_description!r}.\n"
    'Reply JSON: {{"bbox": [x1, y1, x2, y2], "found": true/false}}'
)

VERIFY_POST_HEADER_QUESTION = (
    "Look at the TOP of this cropped feed card. Is a real post header "
    "(author/account/community name, optionally with a timestamp or Promoted/Ad label) "
    "visibly present at the top of the card, or was the header scrolled/clipped off above the top edge?\n"
    'Reply JSON only: {"has_header": true, "reason": "short 3-8 word cue"}'
)

VERIFY_AD_CUES_QUESTION = (
    "Inspect this cropped feed card (including the bottom-right corner and footer strip) for ANY visual advertising/sponsored cues:\n"
    '- A "Promoted", "Sponsored", or "Ad" label near the top\n'
    '- A commercial CTA pill/button anywhere on the card, ESPECIALLY a small button in the bottom-right corner ("Sign Up", "Learn More", "View More", "Apply Now", "Shop Now", "Install", "Download", "Get Started", "Play Now", "Try")\n'
    '- An advertiser domain bar below the media (e.g. "adobe.com", "airbnb.com", "jobs.sap.com")\n'
    'Reply JSON only: {"is_ad": false, "cues": ["short cue"], "reason": "short explanation"}'
)

VERIFY_TITLE_IS_CARD_HEADLINE_TEMPLATE = (
    "Look closely at where the extracted title {title} appears in this cropped feed card.\n"
    "Is {title} the actual post headline text rendered by the social feed UI ABOVE the media/image,\n"
    "OR is it text printed INSIDE an embedded photo, video frame, game graphic, PDF mockup, chart, or screenshot?\n"
    'Reply JSON only: {{"is_card_headline": true, "source_location": "card_headline", "reason": "short cue"}}\n'
    'Valid source_location values: "card_headline", "embedded_graphic", "not_visible".'
)

VERIFY_BODY_NOT_OMITTED_TEMPLATE = (
    "Look strictly BELOW the post headline ({title}) on this cropped feed card.\n"
    "Extracted body_text: {body_text}\n"
    "Is there a clearly visible multi-line text paragraph written by the post author (rendered as normal feed text, NOT inside an image/screenshot and NOT action buttons) that is MISSING from extracted body_text?\n"
    'Reply JSON only: {{"body_omitted": false, "reason": "short cue"}}'
)

VERIFY_EXTRACTION_FIDELITY_TEMPLATE = (
    "Compare this cropped feed card against the extracted fields below:\n"
    "- author: {author}\n"
    "- title: {title}\n"
    "- body_text: {body_text}\n"
    "- is_ad: {is_ad}\n"
    "Check ONLY for major extraction mistakes:\n"
    '- "ok": title and author accurately come from the card\'s actual header/headline\n'
    '- "graphic_text_as_title": title or author was copied from inside an embedded photo, infographic, meme, or screenshot instead of the real post headline/header\n'
    '- "missing_body": a clearly visible multi-line body text paragraph below the headline was omitted\n'
    '- "wrong_or_hallucinated": author/title text does not match what is visibly on the card\n'
    'Reply JSON only: {{"matches": true, "error_kind": "ok", "reason": "short explanation"}}'
)

PLAN_FRAME_ACTION_QUESTION = (
    "You are steering a visual feed reader one viewport at a time (0..1000 grid, y=0 top, y=1000 bottom). "
    "Using the current screenshot and COMPACT MEMORY STATE below, choose EXACTLY ONE next action:\n"
    '- "extract": pick the topmost full-width post card (including Promoted/Ad cards so they are '
    "recorded with is_ad=true) whose author/title header AND main content are visible, NOT already "
    "extracted on this screenshot or in Recently extracted. NEVER extract a bottom-clipped card starting "
    "low on screen (y2 near 1000) whose header/body is cut off — scroll to frame it cleanly first.\n"
    '  JSON: {"action": "extract", "bbox": [x1, y1, x2, y2], "reason": "short reason"}\n'
    '- "scroll": move a specific visual point `anchor_y` (0..1000) to land at `target_y` (0..1000). '
    "To bring the next unread/clipped post cleanly below the top nav bar, set `anchor_y` to that post's "
    "top header y (or the bottom edge y of the last extracted post) and `target_y` just below the top "
    "nav bar (~80..110). To scroll UP if a header was overshot, set `anchor_y` < `target_y`.\n"
    '  JSON: {"action": "scroll", "anchor_y": <int 0..1000>, "target_y": <int 0..1000>, "reason": "short reason"}\n'
    '- "click": click a benign UI control like "See more" or a close button (NEVER ads, login, or CAPTCHAs).\n'
    '  JSON: {"action": "click", "point": [x, y], "reason": "short reason"}\n'
    '- "press_key": send a key like "Escape" to dismiss an overlay.\n'
    '  JSON: {"action": "press_key", "key": "Escape", "reason": "short reason"}\n'
    '- "done": stop when target count is reached or feed clearly ends.\n'
    '  JSON: {"action": "done", "reason": "short reason"}'
)


# ── Shared Parsers & Geometry Helpers ───────────────────────────────────────


def extract_json_obj(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output (handling optional markdown fences)."""
    text = raw_text.strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def coerce_bbox(raw: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [int(round(float(v))) for v in raw]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = (max(0, min(1000, v)) for v in vals)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def token_f1(pred: str, ref: str) -> float:
    p_toks = set(normalize_for_key(pred).split())
    r_toks = set(normalize_for_key(ref).split())
    if not p_toks and not r_toks:
        return 1.0
    if not p_toks or not r_toks:
        return 0.0
    inter = len(p_toks & r_toks)
    if inter == 0:
        return 0.0
    prec = inter / len(p_toks)
    rec = inter / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


# ── Trajectory Unit ─────────────────────────────────────────────────────────


@dataclass
class SubtaskTrajectoryUnit:
    """Uniform request -> reply representation for any archived visual step."""

    unit_id: str
    branch: str
    run_id: str
    seq: int
    subtask: str
    image_path: str
    image_sha256: str = ""
    crop_bbox_0_1000: tuple[int, int, int, int] | None = None
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT
    prompt_text: str = ""
    policy_version: str = ""
    model_key: str = ""
    adapter_name: str | None = None
    raw_response: str = ""
    parsed_result: dict[str, Any] | None = None
    result_text: str = ""
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    target_message_id: str = ""
    tool_call_id: str = ""
    anomalies: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "branch": self.branch,
            "run_id": self.run_id,
            "seq": self.seq,
            "subtask": self.subtask,
            "image_path": self.image_path,
            "image_sha256": self.image_sha256,
            "crop_bbox_0_1000": (
                list(self.crop_bbox_0_1000) if self.crop_bbox_0_1000 else None
            ),
            "policy_version": self.policy_version,
            "model_key": self.model_key,
            "adapter_name": self.adapter_name,
            "raw_response": self.raw_response,
            "parsed_result": self.parsed_result,
            "result_text": self.result_text,
            "tool_arguments": self.tool_arguments,
            "target_message_id": self.target_message_id,
            "tool_call_id": self.tool_call_id,
            "anomalies": list(self.anomalies),
        }


# ── Subtask-specific Parsers, Anomaly Detectors & Scorers ───────────────────

_AD_TS_RE = re.compile(r"^\s*(?:ad|promoted|sponsored)(?:\s*·.*)?$", re.IGNORECASE)
_AD_HINT_RE = re.compile(r"\b(?:promoted|sponsored|advertisement|#ad)\b", re.IGNORECASE)
_PROMPT_ECHO_RE = re.compile(
    r"(?:transcribe only text|never repeat prompt|reply json|close-up crop of one social post)",
    re.IGNORECASE,
)


def parse_state_gate(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None:
        return None, False
    raw_state = str(parsed.get("state", "unknown")).strip().lower()
    try:
        state = PageState(raw_state).value
        valid_state = True
    except ValueError:
        state = PageState.UNKNOWN.value
        valid_state = False
    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0
    out = {
        "state": state,
        "confidence": conf,
        "reason": str(parsed.get("reason", "")).strip(),
        "suggested_action_bbox": (
            list(b)
            if (b := coerce_bbox(parsed.get("suggested_action_bbox"))) is not None
            else None
        ),
    }
    return out, valid_state


def anomalies_state_gate(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    flags: list[str] = []
    if parsed is None:
        return ["malformed_json"]
    state = parsed.get("state", "unknown")
    conf = float(parsed.get("confidence", 0.0))
    if state in ("captcha_or_bot_check", "login_required", "network_error"):
        flags.append(f"non_actionable:{state}")
    elif state == "unknown":
        flags.append("unknown_state")
    if conf < 0.65:
        flags.append("low_confidence")
    return flags


def score_state_gate(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    expected = str(reference.get("expected_state", "")).strip().lower()
    allowed = [str(s).strip().lower() for s in (reference.get("allowed_states") or [])]
    if expected and expected not in allowed:
        allowed.append(expected)
    actual = str(parsed.get("state", "unknown")).strip().lower()
    min_conf = float(reference.get("min_confidence", 0.0))
    conf = float(parsed.get("confidence", 0.0))
    ok = (actual in allowed) and (conf >= min_conf)
    if ok:
        return True, 1.0, f"state={actual} (conf={conf:.2f})"
    return False, 0.0, f"expected={allowed} got={actual} (conf={conf:.2f})"


def parse_detect_posts(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None or not isinstance(parsed.get("posts"), list):
        return None, False
    posts = []
    for item in parsed["posts"]:
        if not isinstance(item, dict):
            continue
        bbox = coerce_bbox(item.get("bbox") or item.get("bbox_2d"))
        if bbox is None:
            continue
        mboxes = [
            list(mb)
            for raw_mb in (item.get("media_bboxes") or [])
            if (mb := coerce_bbox(raw_mb)) is not None
        ]
        posts.append(
            {
                "bbox": list(bbox),
                "completeness": str(item.get("completeness", "complete")),
                "media_bboxes": mboxes,
                "hint": str(item.get("hint", "")),
            }
        )
    posts.sort(key=lambda p: p["bbox"][1])
    return {"posts": posts}, True


def anomalies_detect_posts(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    if parsed is None:
        return ["malformed_json"]
    posts = parsed.get("posts") or []
    flags: list[str] = []
    if not posts:
        flags.append("empty_detection")
        return flags

    # Check side-by-side carousel cards and duplicate overlaps
    for idx, p in enumerate(posts):
        b = tuple(p["bbox"])
        w = b[2] - b[0]
        h = b[3] - b[1]
        for jdx in range(idx + 1, len(posts)):
            b2 = tuple(posts[jdx]["bbox"])
            if bbox_iou(b, b2) >= 0.65:
                flags.append("overlapping_duplicate_boxes")
            # Side-by-side narrow cards (e.g. suggested communities carousel)
            w2 = b2[2] - b2[0]
            h2 = b2[3] - b2[1]
            y_inter = max(0, min(b[3], b2[3]) - max(b[1], b2[1]))
            min_h = max(1, min(h, h2))
            x_inter = max(0, min(b[2], b2[2]) - max(b[0], b2[0]))
            if w < 260 and w2 < 260 and (y_inter / min_h) >= 0.6 and x_inter < 40:
                flags.append("carousel_narrow_card")
    return sorted(set(flags))


def score_detect_posts(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    """Score post detections against required and forbidden reference boxes/hints."""
    if parsed is None:
        return False, 0.0, "malformed_json"
    posts = parsed.get("posts") or []
    pred_boxes = [tuple(p["bbox"]) for p in posts]
    pred_hints = [str(p.get("hint", "")).lower() for p in posts]

    # 1. Forbidden boxes (ads, carousels, sidebars) must NOT be matched
    forbidden_boxes = [
        tuple(int(v) for v in fb)
        for fb in (reference.get("forbidden_bboxes") or [])
        if len(fb) == 4
    ]
    for fb in forbidden_boxes:
        for pb in pred_boxes:
            if bbox_iou(pb, fb) >= float(reference.get("forbidden_iou", 0.4)):
                return False, 0.0, f"forbidden_box_detected:{list(pb)}"

    # 2. Forbidden hint substrings (e.g. "promoted", "adobe", "suggested")
    for sub in reference.get("forbidden_hint_substrings") or []:
        sub_l = str(sub).lower()
        if any(sub_l in h for h in pred_hints):
            return False, 0.0, f"forbidden_hint:{sub}"

    # 3. Forbid side-by-side narrow carousel cards if flagged in reference
    if reference.get("forbid_carousel_cards", False):
        if "carousel_narrow_card" in anomalies_detect_posts(parsed, "", {}):
            return False, 0.0, "carousel_narrow_card_present"

    # 4. Required post count bounds
    min_posts = reference.get("min_posts")
    max_posts = reference.get("max_posts")
    if min_posts is not None and len(posts) < int(min_posts):
        return False, 0.0, f"too_few_posts:{len(posts)}<{min_posts}"
    if max_posts is not None and len(posts) > int(max_posts):
        return False, 0.0, f"too_many_posts:{len(posts)}>{max_posts}"

    # 5. Required post boxes & completeness checks
    required_posts = reference.get("required_posts") or []
    if not required_posts:
        return True, 1.0, f"ok ({len(posts)} posts, 0 forbidden)"

    ious: list[float] = []
    min_iou = float(reference.get("min_iou", 0.5))
    for req in required_posts:
        rb = tuple(int(v) for v in req["bbox"])
        best_iou = 0.0
        best_post = None
        for p in posts:
            iou = bbox_iou(tuple(p["bbox"]), rb)
            if iou > best_iou:
                best_iou = iou
                best_post = p
        ious.append(best_iou)
        if best_post is None or best_iou < min_iou:
            return (
                False,
                sum(ious) / len(required_posts),
                f"missed_required_post (best_iou={best_iou:.2f})",
            )
        req_comp = req.get("completeness")
        if req_comp and best_post.get("completeness") != req_comp:
            return (
                False,
                sum(ious) / len(required_posts),
                f"completeness_mismatch:expected={req_comp} got={best_post.get('completeness')}",
            )

    mean_iou = sum(ious) / len(required_posts)
    return (
        True,
        mean_iou,
        f"matched {len(required_posts)}/{len(required_posts)} (mean_iou={mean_iou:.2f})",
    )


def parse_extract_post(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None:
        return None, False
    tb = coerce_bbox(parsed.get("title_bbox"))
    raw_mboxes = parsed.get("media_bboxes") or []
    single_mb = coerce_bbox(raw_mboxes)
    if single_mb is not None:
        mboxes = [list(single_mb)]
    elif isinstance(raw_mboxes, (list, tuple)):
        mboxes = [
            list(mb) for raw_mb in raw_mboxes if (mb := coerce_bbox(raw_mb)) is not None
        ]
    else:
        mboxes = []
    author = str(parsed.get("author", "")).strip()
    ts = str(parsed.get("timestamp_text", "")).strip()
    raw_is_ad = parsed.get("is_ad", False)
    if isinstance(raw_is_ad, str):
        is_ad = raw_is_ad.strip().lower() in (
            "true",
            "1",
            "yes",
            "ad",
            "promoted",
            "sponsored",
        )
    else:
        is_ad = bool(raw_is_ad)
    if is_ad_label_text(ts):
        is_ad = True
        ts = ""
    elif _AD_HINT_RE.search(author):
        is_ad = True

    vote_label, vote_num = parse_vote_count(parsed.get("vote_count"))
    out = {
        "is_ad": is_ad,
        "author": author,
        "timestamp_text": ts,
        "vote_count": vote_label,
        "vote_count_num": vote_num,
        "title": str(parsed.get("title", "")).strip(),
        "body_text": str(parsed.get("body_text", "")).strip(),
        "title_bbox": list(tb) if tb is not None else None,
        "media_bboxes": mboxes,
    }
    return out, True


def anomalies_extract_post(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    if parsed is None:
        return ["malformed_json"]
    flags: list[str] = []
    author = parsed.get("author", "")
    ts = parsed.get("timestamp_text", "")
    title = parsed.get("title", "")
    body = parsed.get("body_text", "")
    is_ad = bool(parsed.get("is_ad", False))

    if not title and not body:
        flags.append("empty_extraction")
    raw_obj = extract_json_obj(raw_text) if raw_text else None
    raw_ts = (
        str(raw_obj.get("timestamp_text", "")).strip()
        if isinstance(raw_obj, dict)
        else ""
    )
    raw_is_ad = (
        bool(raw_obj.get("is_ad", False)) if isinstance(raw_obj, dict) else is_ad
    )
    # Cleanly marked ads (is_ad=true, no "Ad" leaked into timestamp_text) are expected,
    # NOT anomalies. Flag only when ad labels leaked into timestamp_text or went unmarked.
    if (
        _AD_TS_RE.match(ts)
        or _AD_TS_RE.match(raw_ts)
        or (not raw_is_ad and _AD_HINT_RE.search(author))
    ):
        flags.append("promoted_ad_extracted")
    if not author and not title and body:
        flags.append("missing_header")
    elif not title and len(body) >= 12 and "\n" not in body and len(body) <= 220:
        flags.append("title_missing_in_body")
    if _PROMPT_ECHO_RE.search(title) or _PROMPT_ECHO_RE.search(body):
        flags.append("prompt_echo")
    if author:
        if re.match(r"^(?:t/|/[A-Za-z])", author):
            flags.append("ocr_subreddit_prefix_glitch")
        if author.strip().lower() == "vii":
            flags.append("author_hallucinated_vii")

    # Link extraction supervision: flag degenerate/null title_bbox and missed post_url probes
    tb = parsed.get("title_bbox")
    is_degenerate_tb = (
        isinstance(tb, (list, tuple))
        and len(tb) == 4
        and tb[0] <= 15
        and tb[1] <= 15
        and tb[2] >= 985
        and tb[3] >= 985
    )
    raw_has_tb_key = isinstance(raw_obj, dict) and "title_bbox" in raw_obj
    if not is_ad and title:
        if is_degenerate_tb or (tb is None and raw_has_tb_key):
            flags.append("missing_title_bbox")

    tool_args = meta.get("tool_arguments") if isinstance(meta, dict) else None
    if (
        isinstance(tool_args, dict)
        and "post_url" in tool_args
        and tool_args.get("link_probe_attempted", True)
    ):
        post_url = str(tool_args.get("post_url") or "").strip()
        if not is_ad and (title or body) and not post_url:
            flags.append("missing_post_url")
    return sorted(set(flags))


def score_extract_post(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"

    author = parsed.get("author", "")
    title = parsed.get("title", "")
    body = parsed.get("body_text", "")
    ts = parsed.get("timestamp_text", "")

    # Check if reference forbids specific anomalies
    anoms = anomalies_extract_post(parsed, "", {})
    for forb_a in reference.get("forbid_anomalies") or []:
        if forb_a in anoms:
            return False, 0.0, f"forbidden_anomaly:{forb_a}"

    if reference.get("require_non_empty_title") and not title:
        return False, 0.0, "empty_title"
    if reference.get("require_non_empty_author") and not author:
        return False, 0.0, "empty_author"
    if reference.get("forbid_prompt_echo", True) and "prompt_echo" in anoms:
        return False, 0.0, "prompt_echo"

    scores: list[float] = []
    if "expected_is_ad" in reference and reference["expected_is_ad"] is not None:
        exp_ad = bool(reference["expected_is_ad"])
        got_ad = bool(parsed.get("is_ad", False))
        if got_ad != exp_ad:
            return False, 0.0, f"is_ad_mismatch:expected={exp_ad} got={got_ad}"
        scores.append(1.0)

    if "expected_vote_count" in reference and reference["expected_vote_count"]:
        exp_v = str(reference["expected_vote_count"]).strip().lower()
        got_v = str(parsed.get("vote_count") or "").strip().lower()
        if exp_v != got_v:
            return (
                False,
                0.0,
                f"vote_count_mismatch:expected={reference['expected_vote_count']!r} got={parsed.get('vote_count')!r}",
            )
        scores.append(1.0)

    if "expected_author" in reference and reference["expected_author"]:
        exp_a = normalize_for_key(str(reference["expected_author"]))
        got_a = normalize_for_key(author)
        if exp_a != got_a and exp_a not in got_a:
            return (
                False,
                0.0,
                f"author_mismatch:expected={reference['expected_author']!r} got={author!r}",
            )
        scores.append(1.0)

    if "expected_title" in reference and reference["expected_title"]:
        f1 = token_f1(title, str(reference["expected_title"]))
        min_f1 = float(reference.get("min_title_f1", 0.7))
        scores.append(f1)
        if f1 < min_f1:
            return False, f1, f"title_f1_low:{f1:.2f}<{min_f1:.2f} (got={title!r})"

    if "expected_body" in reference and reference["expected_body"]:
        f1 = token_f1(body, str(reference["expected_body"]))
        min_f1 = float(reference.get("min_body_f1", 0.6))
        scores.append(f1)
        if f1 < min_f1:
            return False, f1, f"body_f1_low:{f1:.2f}<{min_f1:.2f}"

    if "expected_text_contains" in reference:
        combined = f"{author} {ts} {title} {body}".lower()
        for sub in reference["expected_text_contains"] or []:
            if str(sub).lower() not in combined:
                return False, 0.0, f"missing_substring:{sub!r}"
        scores.append(1.0)

    if "forbidden_substrings" in reference:
        combined = f"{author} {ts} {title} {body}".lower()
        for sub in reference["forbidden_substrings"] or []:
            if str(sub).lower() in combined:
                return False, 0.0, f"forbidden_substring:{sub!r}"

    if reference.get("require_title_bbox"):
        tb = parsed.get("title_bbox")
        is_degenerate = (
            isinstance(tb, (list, tuple))
            and len(tb) == 4
            and tb[0] <= 15
            and tb[1] <= 15
            and tb[2] >= 985
            and tb[3] >= 985
        )
        if tb is None or is_degenerate:
            return False, 0.0, f"invalid_title_bbox:{tb!r}"
        scores.append(1.0)

    final_score = sum(scores) / len(scores) if scores else (0.0 if anoms else 1.0)
    return True, final_score, f"ok (score={final_score:.2f})"


def parse_locate_element(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None:
        return None, False
    found = bool(parsed.get("found", True))
    bbox = coerce_bbox(parsed.get("bbox") or parsed.get("bbox_2d"))
    return {"found": found, "bbox": list(bbox) if bbox is not None else None}, True


def anomalies_locate_element(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    if parsed is None:
        return ["malformed_json"]
    if parsed.get("found") and not parsed.get("bbox"):
        return ["found_without_bbox"]
    return []


def score_locate_element(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    exp_found = bool(reference.get("expected_found", True))
    if not exp_found:
        ok = not parsed.get("found")
        return ok, 1.0 if ok else 0.0, f"expected_found=False got={parsed.get('found')}"
    bbox = parsed.get("bbox")
    if not bbox or len(bbox) != 4:
        return False, 0.0, "no_bbox"
    gt = tuple(int(v) for v in reference["gt_bbox_0_1000"])
    pb = tuple(int(v) for v in bbox)
    iou = bbox_iou(pb, gt)
    cx, cy = (pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0
    center_in = gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]
    min_iou = float(reference.get("min_iou", 0.35))
    ok = center_in and iou >= min_iou
    return ok, iou, f"iou={iou:.2f} center_in={center_in}"


def anomalies_visual_scroll(result_text: str) -> list[str]:
    flags: list[str] = []
    if "stalled" in result_text:
        flags.append("scroll_stalled")
    if "uncertain" in result_text:
        flags.append("scroll_uncertain")
    if "bands=0/" in result_text or "bands=1/" in result_text:
        flags.append("scroll_low_agreement")
    return flags


_VALID_PLANNER_ACTIONS = ("extract", "scroll", "click", "press_key", "done")


def parse_plan_frame_action(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None:
        return None, False
    action = str(parsed.get("action", "")).strip().lower()
    if action not in _VALID_PLANNER_ACTIONS:
        return None, False

    bbox = coerce_bbox(parsed.get("bbox") or parsed.get("bbox_2d"))
    point: list[int] | None = None
    raw_pt = parsed.get("point") or parsed.get("xy")
    if isinstance(raw_pt, (list, tuple)) and len(raw_pt) == 2:
        try:
            point = [
                max(0, min(1000, int(round(float(raw_pt[0]))))),
                max(0, min(1000, int(round(float(raw_pt[1]))))),
            ]
        except (TypeError, ValueError):
            point = None

    anchor_y: int | None = None
    target_y: int | None = None
    if parsed.get("anchor_y") is not None and parsed.get("target_y") is not None:
        try:
            anchor_y = max(0, min(1000, int(round(float(parsed["anchor_y"])))))
            target_y = max(0, min(1000, int(round(float(parsed["target_y"])))))
        except (TypeError, ValueError):
            anchor_y, target_y = None, None

    direction = str(parsed.get("direction", "down")).strip().lower()
    if direction not in ("down", "up"):
        direction = "down"
    try:
        frac = float(parsed.get("fraction", 0.40))
    except (TypeError, ValueError):
        frac = 0.40

    if anchor_y is not None and target_y is not None:
        delta_grid = anchor_y - target_y
        direction = "down" if delta_grid >= 0 else "up"
        frac = abs(delta_grid) / 1000.0
    frac = max(0.08, min(0.85, frac))

    key = str(parsed.get("key", "")).strip()
    reason = str(parsed.get("reason", "")).strip()

    valid = True
    if action == "extract" and bbox is None:
        valid = False
    elif action == "click" and point is None:
        valid = False
    elif action == "press_key" and not key:
        valid = False
    elif action == "scroll" and anchor_y is not None and target_y is not None:
        if abs(anchor_y - target_y) < 30:
            valid = False

    out = {
        "action": action,
        "bbox": list(bbox) if bbox is not None else None,
        "direction": direction,
        "fraction": round(frac, 3),
        "anchor_y": anchor_y,
        "target_y": target_y,
        "point": point,
        "key": key,
        "reason": reason,
    }
    return out, valid


def anomalies_plan_frame_action(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    if parsed is None:
        return ["malformed_json"]
    flags: list[str] = []
    action = str(parsed.get("action", ""))
    if action not in _VALID_PLANNER_ACTIONS:
        flags.append("invalid_action")
        return flags
    if action == "extract":
        bb = parsed.get("bbox")
        if not bb or len(bb) != 4:
            flags.append("extract_missing_bbox")
        else:
            w = bb[2] - bb[0]
            h = bb[3] - bb[1]
            if w < 260:
                flags.append("carousel_narrow_card")
            if h < 60:
                flags.append("extract_too_short")
            if bb[3] >= 985 and bb[1] >= 550:
                flags.append("extract_bottom_clipped")
    elif action == "click":
        if not parsed.get("point"):
            flags.append("click_missing_point")
    elif action == "scroll":
        if parsed.get("anchor_y") is not None and parsed.get("target_y") is not None:
            if abs(int(parsed["anchor_y"]) - int(parsed["target_y"])) > 850:
                flags.append("scroll_oversized_fraction")
        elif float(parsed.get("fraction", 0.40)) > 0.70:
            flags.append("scroll_oversized_fraction")
    elif action == "press_key":
        if not parsed.get("key"):
            flags.append("press_key_missing_key")
    return flags


def score_plan_frame_action(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    action = str(parsed.get("action", "")).lower()
    allowed = [str(a).strip().lower() for a in (reference.get("allowed_actions") or [])]
    exp = str(reference.get("expected_action", "")).strip().lower()
    if exp and exp not in allowed:
        allowed.append(exp)
    if allowed and action not in allowed:
        return False, 0.0, f"expected={allowed} got={action}"

    if action == "scroll":
        if reference.get("expected_direction"):
            exp_dir = str(reference["expected_direction"]).strip().lower()
            got_dir = str(parsed.get("direction", "")).strip().lower()
            if got_dir != exp_dir:
                return False, 0.0, f"direction expected={exp_dir} got={got_dir}"
        if reference.get("next_header_y_0_1000") is not None:
            next_y = int(reference["next_header_y_0_1000"])
            if (
                parsed.get("anchor_y") is not None
                and parsed.get("target_y") is not None
            ):
                shift = int(parsed["anchor_y"]) - int(parsed["target_y"])
            else:
                sgn = 1 if parsed.get("direction", "down") == "down" else -1
                shift = int(round(sgn * float(parsed.get("fraction", 0.4)) * 1000.0))
            landed_y = next_y - shift
            lo, hi = reference.get("target_landing_y_range") or [55, 240]
            ok = lo <= landed_y <= hi
            dist = 0 if ok else min(abs(landed_y - lo), abs(landed_y - hi))
            score = max(0.0, 1.0 - dist / 400.0)
            return ok, round(score, 3), f"landed_y={landed_y} target=[{lo},{hi}]"

    if action == "extract":
        bb = parsed.get("bbox")
        if not bb or len(bb) != 4:
            return False, 0.0, "extract_missing_bbox"
        pb = (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
        for fb in reference.get("forbidden_bboxes") or []:
            if bbox_iou(pb, tuple(int(v) for v in fb)) >= 0.45:
                return False, 0.0, "matched_forbidden_bbox"
        if reference.get("gt_bbox_0_1000"):
            gt = tuple(int(v) for v in reference["gt_bbox_0_1000"])
            iou = bbox_iou(pb, gt)
            min_iou = float(reference.get("min_iou", 0.40))
            return iou >= min_iou, iou, f"extract iou={iou:.2f}"

    if action == "click" and reference.get("gt_bbox_0_1000"):
        pt = parsed.get("point")
        if not pt or len(pt) != 2:
            return False, 0.0, "click_missing_point"
        gt = tuple(int(v) for v in reference["gt_bbox_0_1000"])
        inside = gt[0] <= pt[0] <= gt[2] and gt[1] <= pt[1] <= gt[3]
        return inside, 1.0 if inside else 0.0, f"click_in_box={inside}"

    return True, 1.0, f"action={action}"


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def parse_verify_post_header(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None or "has_header" not in parsed:
        return None, False
    return {
        "has_header": _coerce_bool(parsed.get("has_header")),
        "reason": str(parsed.get("reason", "")).strip(),
    }, True


def anomalies_verify_post_header(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    return ["malformed_json"] if parsed is None else []


def score_verify_post_header(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    if "expected_has_header" in reference:
        exp = bool(reference["expected_has_header"])
        got = bool(parsed.get("has_header"))
        if got != exp:
            return False, 0.0, f"has_header_mismatch:expected={exp} got={got}"
    return True, 1.0, "ok"


def parse_verify_ad_cues(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None or "is_ad" not in parsed:
        return None, False
    raw_cues = parsed.get("cues") or []
    cues = (
        [str(c).strip() for c in raw_cues if str(c).strip()]
        if isinstance(raw_cues, list)
        else ([str(raw_cues).strip()] if str(raw_cues).strip() else [])
    )
    return {
        "is_ad": _coerce_bool(parsed.get("is_ad")),
        "cues": cues[:6],
        "reason": str(parsed.get("reason", "")).strip(),
    }, True


def anomalies_verify_ad_cues(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    return ["malformed_json"] if parsed is None else []


def score_verify_ad_cues(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    if "expected_is_ad" in reference:
        exp = bool(reference["expected_is_ad"])
        got = bool(parsed.get("is_ad"))
        if got != exp:
            return False, 0.0, f"is_ad_mismatch:expected={exp} got={got}"
    return True, 1.0, "ok"


_VALID_FIDELITY_KINDS = {
    "ok",
    "graphic_text_as_title",
    "missing_body",
    "wrong_or_hallucinated",
}


def parse_verify_extraction_fidelity(
    raw_text: str,
) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None:
        return None, False
    if "matches" not in parsed and "error_kind" not in parsed:
        return None, False
    kind = str(parsed.get("error_kind", "ok")).strip().lower()
    if kind not in _VALID_FIDELITY_KINDS:
        kind = (
            "ok"
            if _coerce_bool(parsed.get("matches"), True)
            else "wrong_or_hallucinated"
        )
    matches = _coerce_bool(parsed.get("matches"), kind == "ok")
    if not matches and kind == "ok":
        kind = "wrong_or_hallucinated"
    elif matches and kind != "ok":
        matches = False
    return {
        "matches": matches,
        "error_kind": kind,
        "reason": str(parsed.get("reason", "")).strip(),
    }, True


def anomalies_verify_extraction_fidelity(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    return ["malformed_json"] if parsed is None else []


def score_verify_extraction_fidelity(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    if "expected_matches" in reference:
        exp = bool(reference["expected_matches"])
        got = bool(parsed.get("matches"))
        if got != exp:
            return False, 0.0, f"matches_mismatch:expected={exp} got={got}"
    if "expected_error_kind" in reference:
        exp_k = str(reference["expected_error_kind"]).strip().lower()
        got_k = str(parsed.get("error_kind", "")).strip().lower()
        if got_k != exp_k:
            return False, 0.0, f"error_kind_mismatch:expected={exp_k} got={got_k}"
    return True, 1.0, "ok"


_VALID_TITLE_LOCATIONS = {"card_headline", "embedded_graphic", "not_visible"}


def parse_verify_title_is_card_headline(
    raw_text: str,
) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None:
        return None, False
    if "is_card_headline" not in parsed and "source_location" not in parsed:
        return None, False
    loc = str(parsed.get("source_location", "")).strip().lower()
    is_head = _coerce_bool(
        parsed.get("is_card_headline"),
        loc == "card_headline" if loc else True,
    )
    if loc not in _VALID_TITLE_LOCATIONS:
        loc = "card_headline" if is_head else "embedded_graphic"
    if loc != "card_headline":
        is_head = False
    return {
        "is_card_headline": is_head,
        "source_location": loc,
        "reason": str(parsed.get("reason", "")).strip(),
    }, True


def anomalies_verify_title_is_card_headline(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    return ["malformed_json"] if parsed is None else []


def score_verify_title_is_card_headline(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    if "expected_is_card_headline" in reference:
        exp = bool(reference["expected_is_card_headline"])
        got = bool(parsed.get("is_card_headline"))
        if got != exp:
            return False, 0.0, f"is_card_headline_mismatch:expected={exp} got={got}"
    if "expected_source_location" in reference:
        exp_l = str(reference["expected_source_location"]).strip().lower()
        got_l = str(parsed.get("source_location", "")).strip().lower()
        if got_l != exp_l:
            return False, 0.0, f"source_location_mismatch:expected={exp_l} got={got_l}"
    return True, 1.0, "ok"


def parse_verify_body_not_omitted(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    parsed = extract_json_obj(raw_text)
    if parsed is None or "body_omitted" not in parsed:
        return None, False
    return {
        "body_omitted": _coerce_bool(parsed.get("body_omitted")),
        "reason": str(parsed.get("reason", "")).strip(),
    }, True


def anomalies_verify_body_not_omitted(
    parsed: dict[str, Any] | None, raw_text: str, meta: dict[str, Any]
) -> list[str]:
    return ["malformed_json"] if parsed is None else []


def score_verify_body_not_omitted(
    parsed: dict[str, Any] | None, reference: dict[str, Any]
) -> tuple[bool, float, str]:
    if parsed is None:
        return False, 0.0, "malformed_json"
    if "expected_body_omitted" in reference:
        exp = bool(reference["expected_body_omitted"])
        got = bool(parsed.get("body_omitted"))
        if got != exp:
            return False, 0.0, f"body_omitted_mismatch:expected={exp} got={got}"
    return True, 1.0, "ok"


# ── Subtask Registry ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SubtaskSpec:
    name: str
    default_prompt: str
    max_prompt_chars: int
    max_new_tokens: int
    parser: Callable[[str], tuple[dict[str, Any] | None, bool]]
    anomaly_detector: Callable[[dict[str, Any] | None, str, dict[str, Any]], list[str]]
    scorer: Callable[[dict[str, Any] | None, dict[str, Any]], tuple[bool, float, str]]
    uses_crop_bbox: bool = False


SUBTASK_SPECS: dict[str, SubtaskSpec] = {
    "assess_page_state": SubtaskSpec(
        name="assess_page_state",
        default_prompt=STATE_GATE_QUESTION,
        max_prompt_chars=1400,
        max_new_tokens=160,
        parser=parse_state_gate,
        anomaly_detector=anomalies_state_gate,
        scorer=score_state_gate,
        uses_crop_bbox=False,
    ),
    "detect_visible_posts": SubtaskSpec(
        name="detect_visible_posts",
        default_prompt=DETECT_POSTS_QUESTION,
        max_prompt_chars=1600,
        max_new_tokens=512,
        parser=parse_detect_posts,
        anomaly_detector=anomalies_detect_posts,
        scorer=score_detect_posts,
        uses_crop_bbox=False,
    ),
    "extract_post": SubtaskSpec(
        name="extract_post",
        default_prompt=EXTRACT_POST_QUESTION,
        max_prompt_chars=1400,
        max_new_tokens=512,
        parser=parse_extract_post,
        anomaly_detector=anomalies_extract_post,
        scorer=score_extract_post,
        uses_crop_bbox=True,
    ),
    "locate_element": SubtaskSpec(
        name="locate_element",
        default_prompt=LOCATE_ELEMENT_TEMPLATE,
        max_prompt_chars=800,
        max_new_tokens=96,
        parser=parse_locate_element,
        anomaly_detector=anomalies_locate_element,
        scorer=score_locate_element,
        uses_crop_bbox=False,
    ),
    "plan_frame_action": SubtaskSpec(
        name="plan_frame_action",
        default_prompt=PLAN_FRAME_ACTION_QUESTION,
        max_prompt_chars=1850,
        max_new_tokens=180,
        parser=parse_plan_frame_action,
        anomaly_detector=anomalies_plan_frame_action,
        scorer=score_plan_frame_action,
        uses_crop_bbox=False,
    ),
    "verify_post_header": SubtaskSpec(
        name="verify_post_header",
        default_prompt=VERIFY_POST_HEADER_QUESTION,
        max_prompt_chars=700,
        max_new_tokens=64,
        parser=parse_verify_post_header,
        anomaly_detector=anomalies_verify_post_header,
        scorer=score_verify_post_header,
        uses_crop_bbox=True,
    ),
    "verify_ad_cues": SubtaskSpec(
        name="verify_ad_cues",
        default_prompt=VERIFY_AD_CUES_QUESTION,
        max_prompt_chars=750,
        max_new_tokens=80,
        parser=parse_verify_ad_cues,
        anomaly_detector=anomalies_verify_ad_cues,
        scorer=score_verify_ad_cues,
        uses_crop_bbox=True,
    ),
    "verify_extraction_fidelity": SubtaskSpec(
        name="verify_extraction_fidelity",
        default_prompt=VERIFY_EXTRACTION_FIDELITY_TEMPLATE,
        max_prompt_chars=900,
        max_new_tokens=96,
        parser=parse_verify_extraction_fidelity,
        anomaly_detector=anomalies_verify_extraction_fidelity,
        scorer=score_verify_extraction_fidelity,
        uses_crop_bbox=True,
    ),
    "verify_title_is_card_headline": SubtaskSpec(
        name="verify_title_is_card_headline",
        default_prompt=VERIFY_TITLE_IS_CARD_HEADLINE_TEMPLATE,
        max_prompt_chars=750,
        max_new_tokens=64,
        parser=parse_verify_title_is_card_headline,
        anomaly_detector=anomalies_verify_title_is_card_headline,
        scorer=score_verify_title_is_card_headline,
        uses_crop_bbox=True,
    ),
    "verify_body_not_omitted": SubtaskSpec(
        name="verify_body_not_omitted",
        default_prompt=VERIFY_BODY_NOT_OMITTED_TEMPLATE,
        max_prompt_chars=750,
        max_new_tokens=64,
        parser=parse_verify_body_not_omitted,
        anomaly_detector=anomalies_verify_body_not_omitted,
        scorer=score_verify_body_not_omitted,
        uses_crop_bbox=True,
    ),
}


def get_subtask_spec(name: str) -> SubtaskSpec:
    if name not in SUBTASK_SPECS:
        raise KeyError(f"Unknown visual subtask: {name!r}")
    return SUBTASK_SPECS[name]


def default_subtask_prompts() -> dict[str, str]:
    return {name: spec.default_prompt for name, spec in SUBTASK_SPECS.items()}

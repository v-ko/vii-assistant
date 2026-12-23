"""Composable single-focus VLM steps & fail-closed input dispatch safety gate.

Prompt structure places shared system prompt + shared image FIRST and the
varying task question as the final user message so consecutive steps on the
same screenshot (State Gate -> Post Detection) achieve genuine KV prefix cache
hits on ``vii-inference``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from PIL import Image

from assistant.experiments.evaluation import parse_bbox_from_response
from assistant.visual.archive import TrajectoryArchive
from assistant.visual.models import (
    CapturedFrame,
    CompactMemoryState,
    DetectedPostRegion,
    ExtractedPost,
    FrameAction,
    MediaCrop,
    PageState,
    PageStateAssessment,
    compute_post_key,
    extract_post_id_from_url,
    parse_relative_posted_at,
)
from assistant.visual.scroll import frame_pixel_diff, is_blank_or_uniform_frame
from assistant.visual.subtasks import (
    DETECT_POSTS_QUESTION,
    EXTRACT_POST_QUESTION,
    PLAN_FRAME_ACTION_QUESTION,
    SHARED_VISUAL_SYSTEM_PROMPT,
    STATE_GATE_QUESTION,
    coerce_bbox as _coerce_bbox,
    extract_json_obj as _extract_json_obj,
    parse_extract_post,
    parse_plan_frame_action,
)
from assistant.visual.vlm_client import VlmClient, resize_for_vlm

log = logging.getLogger(__name__)


def build_shared_image_prefix(
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Build prefix messages ending with the shared image for KV checkpointing."""
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [{"type": "image"}]},
    ]


def build_question_messages(
    question: str,
    *,
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Append a task-specific question AFTER the shared image prefix."""
    return build_shared_image_prefix(system_prompt) + [
        {"role": "user", "content": [{"type": "text", "text": question}]}
    ]


class HumanInterventionRequired(RuntimeError):
    """Raised by the fail-closed input safety gate whenever automation must pause."""

    def __init__(self, assessment: PageStateAssessment, message: str = "") -> None:
        self.assessment = assessment
        super().__init__(
            message
            or f"Automation paused ({assessment.state.value}, conf={assessment.confidence:.2f}): {assessment.reason}"
        )


class GuardedSurface:
    """Wraps a ``VisualSurface`` with a fail-closed safety gate AT input dispatch.

    Right before every synthetic click/scroll/type/key action, recaptures the
    viewport. If the viewport changed materially since the last assessment (or
    no assessment exists / expired), re-runs ``reassess_fn`` (or fails closed).
    Any blank capture, uncertainty, or mid-run challenge immediately blocks input
    and raises ``HumanInterventionRequired``.
    """

    def __init__(
        self,
        surface,
        *,
        reassess_fn=None,
        min_confidence: float = 0.55,
        max_assessment_age_s: float = 60.0,
        change_diff_threshold: float = 0.008,
    ) -> None:
        self._surface = surface
        self._reassess_fn = reassess_fn
        self._min_confidence = min_confidence
        self._max_assessment_age_s = max_assessment_age_s
        self._change_diff_threshold = change_diff_threshold
        self._current_frame: CapturedFrame | None = None
        self._assessed_frame: CapturedFrame | None = None
        self._current_assessment: PageStateAssessment | None = None

    @property
    def raw_surface(self):
        return self._surface

    @property
    def last_assessment(self) -> PageStateAssessment | None:
        return self._current_assessment

    def record_assessment(
        self, frame: CapturedFrame, assessment: PageStateAssessment
    ) -> None:
        self._current_frame = frame
        self._assessed_frame = frame
        self._current_assessment = assessment

    def invalidate_assessment(self) -> None:
        self._current_assessment = None
        self._assessed_frame = None

    async def verify_fresh_and_actionable(self) -> None:
        """Recapture right before input dispatch and enforce a fresh actionable gate."""
        fresh = await self._surface.capture()
        self._current_frame = fresh
        if is_blank_or_uniform_frame(fresh):
            raise HumanInterventionRequired(
                PageStateAssessment(
                    state=PageState.UNKNOWN,
                    confidence=0.0,
                    reason="Blank or uniform viewport capture detected before input dispatch",
                    frame_sha256=fresh.sha256,
                    parse_ok=False,
                )
            )

        a = self._current_assessment
        needs_reassess = (
            a is None
            or self._assessed_frame is None
            or (time.monotonic() - a.assessed_at) > self._max_assessment_age_s
            or (
                fresh.sha256 != self._assessed_frame.sha256
                and frame_pixel_diff(fresh, self._assessed_frame)
                > self._change_diff_threshold
            )
        )
        if needs_reassess:
            if self._reassess_fn is not None:
                a = await self._reassess_fn(fresh)
                self.record_assessment(fresh, a)
            else:
                raise HumanInterventionRequired(
                    PageStateAssessment(
                        state=PageState.UNKNOWN,
                        confidence=0.0,
                        reason="Viewport changed or assessment missing/expired before input dispatch",
                        frame_sha256=fresh.sha256,
                        parse_ok=False,
                    )
                )

        assert a is not None
        if not a.is_actionable(min_confidence=self._min_confidence):
            raise HumanInterventionRequired(a)

    async def open_url(self, url: str) -> None:
        self.invalidate_assessment()
        await self._surface.open_url(url)

    async def capture(self) -> CapturedFrame:
        frame = await self._surface.capture()
        self._current_frame = frame
        return frame

    async def wait_visual_settle(self, **kwargs) -> CapturedFrame:
        frame = await self._surface.wait_visual_settle(**kwargs)
        self._current_frame = frame
        return frame

    async def click(self, x: int, y: int, button: str = "left") -> None:
        await self.verify_fresh_and_actionable()
        self.invalidate_assessment()
        await self._surface.click(x, y, button=button)

    async def scroll(self, x: int, y: int, delta_y: int, steps: int = 4) -> None:
        await self.verify_fresh_and_actionable()
        self.invalidate_assessment()
        await self._surface.scroll(x, y, delta_y, steps=steps)

    async def type_text(self, text: str) -> None:
        await self.verify_fresh_and_actionable()
        self.invalidate_assessment()
        await self._surface.type_text(text)

    async def press_key(self, key: str, modifiers: list[str] | None = None) -> None:
        await self.verify_fresh_and_actionable()
        self.invalidate_assessment()
        await self._surface.press_key(key, modifiers=modifiers)

    async def probe_link_at(self, x: int, y: int) -> str:
        """Read-only assistive pointer hover to inspect native link URL (does not click)."""
        if hasattr(self._surface, "probe_link_at"):
            return await self._surface.probe_link_at(x, y)
        return ""

    async def close(self) -> None:
        await self._surface.close()


# ── Single-focus VLM Steps ──────────────────────────────────────────────────


async def assess_page_state(
    vlm: VlmClient,
    frame: CapturedFrame,
    *,
    vlm_image: Image.Image | None = None,
    checkpoint_id: str | None = None,
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
    question_prompt: str = STATE_GATE_QUESTION,
    use_adapter: bool = False,
) -> tuple[PageStateAssessment, dict[str, Any]]:
    """Run the fail-closed State Assessment Gate on ``frame``."""
    now = time.monotonic()
    if is_blank_or_uniform_frame(frame):
        return (
            PageStateAssessment(
                state=PageState.LOADING,
                confidence=0.95,
                reason="Viewport frame is blank or uniform",
                frame_sha256=frame.sha256,
                assessed_at=now,
                parse_ok=True,
            ),
            {"status": "skipped_blank"},
        )

    img = vlm_image if vlm_image is not None else resize_for_vlm(frame.to_pil())
    msgs = build_question_messages(question_prompt, system_prompt=system_prompt)
    res = await vlm.generate(
        msgs,
        [img],
        generation_params={"max_new_tokens": 160, "temperature": 0.0},
        checkpoint_id=checkpoint_id,
        use_adapter=use_adapter,
    )
    if res.get("status") != "success":
        return (
            PageStateAssessment(
                state=PageState.UNKNOWN,
                confidence=0.0,
                reason=f"VLM error: {res.get('error_message', 'unknown')}",
                frame_sha256=frame.sha256,
                assessed_at=now,
                raw_response=str(res),
                parse_ok=False,
            ),
            res,
        )

    raw_text = str(res.get("text", ""))
    parsed = _extract_json_obj(raw_text)
    if parsed is None:
        return (
            PageStateAssessment(
                state=PageState.UNKNOWN,
                confidence=0.0,
                reason="Malformed non-JSON state assessment response",
                frame_sha256=frame.sha256,
                assessed_at=now,
                raw_response=raw_text,
                parse_ok=False,
            ),
            res,
        )

    raw_state = str(parsed.get("state", "unknown")).strip().lower()
    try:
        state = PageState(raw_state)
    except ValueError:
        state = PageState.UNKNOWN

    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.0))))
    except (TypeError, ValueError):
        conf = 0.0

    assessment = PageStateAssessment(
        state=state,
        confidence=conf,
        reason=str(parsed.get("reason", "")).strip(),
        suggested_action_bbox=_coerce_bbox(parsed.get("suggested_action_bbox")),
        frame_sha256=frame.sha256,
        assessed_at=time.monotonic(),
        raw_response=raw_text,
        parse_ok=(state != PageState.UNKNOWN or raw_state == "unknown"),
    )
    return assessment, res


async def detect_visible_posts(
    vlm: VlmClient,
    frame: CapturedFrame,
    *,
    vlm_image: Image.Image | None = None,
    checkpoint_id: str | None = None,
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
    question_prompt: str = DETECT_POSTS_QUESTION,
    use_adapter: bool = False,
) -> tuple[list[DetectedPostRegion], dict[str, Any]]:
    """Detect visible post cards on ``frame`` (reuses shared image KV checkpoint)."""
    img = vlm_image if vlm_image is not None else resize_for_vlm(frame.to_pil())
    msgs = build_question_messages(question_prompt, system_prompt=system_prompt)
    res = await vlm.generate(
        msgs,
        [img],
        generation_params={"max_new_tokens": 512, "temperature": 0.0},
        checkpoint_id=checkpoint_id,
        use_adapter=use_adapter,
    )
    if res.get("status") != "success":
        return [], res

    raw_text = str(res.get("text", ""))
    parsed = _extract_json_obj(raw_text)
    if parsed is None or not isinstance(parsed.get("posts"), list):
        return [], res

    regions: list[DetectedPostRegion] = []
    for item in parsed["posts"]:
        if not isinstance(item, dict):
            continue
        bbox = _coerce_bbox(item.get("bbox") or item.get("bbox_2d"))
        if bbox is None:
            continue
        media_boxes: list[tuple[int, int, int, int]] = []
        for mb in item.get("media_bboxes") or []:
            cb = _coerce_bbox(mb)
            if cb is not None:
                media_boxes.append(cb)
        regions.append(
            DetectedPostRegion(
                bbox_0_1000=bbox,
                completeness=str(item.get("completeness", "complete")),
                media_bboxes_0_1000=media_boxes,
                brief_hint=str(item.get("hint", "")),
            )
        )
    regions.sort(key=lambda r: r.bbox_0_1000[1])
    return regions, res


def _is_bare_container_url(url: str, platform: str) -> bool:
    """True for subreddit/profile header links that are weaker than a post permalink."""
    u = url.strip().lower()
    if platform == "reddit":
        # e.g. https://www.reddit.com/r/science/ or https://www.reddit.com/user/foo/
        if "/comments/" in u or "redd.it/" in u:
            return False
        if "reddit.com/r/" in u or "reddit.com/user/" in u or "reddit.com/u/" in u:
            return True
    return False


def build_link_probe_points(
    frame: CapturedFrame,
    region_bbox_0_1000: tuple[int, int, int, int],
    title_bbox_0_1000: tuple[int, int, int, int] | None,
) -> list[tuple[int, int]]:
    """Build ordered logical-pixel hover probe points for a post card.

    Probes left-aligned and centered points across ``title_bbox`` first (skipping
    degenerate full-card boxes like ``[0, 0, 1000, 1000]``), then falls back to
    upper-left title bands, header/timestamp area, and the bottom comments bar.
    """
    px1, py1, px2, py2 = frame.grid_0_1000_to_raw_bbox(region_bbox_0_1000)
    crop_w = max(1, px2 - px1)
    crop_h = max(1, py2 - py1)
    scale_x = frame.logical_width / float(max(1, frame.raw_width))
    scale_y = frame.logical_height / float(max(1, frame.raw_height))

    def _to_logical(rx: float, ry: float) -> tuple[int, int]:
        lx = max(1, min(frame.logical_width - 2, round(rx * scale_x)))
        ly = max(1, min(frame.logical_height - 2, round(ry * scale_y)))
        return (lx, ly)

    raw_candidates: list[tuple[float, float]] = []
    tb = _coerce_bbox(title_bbox_0_1000) if title_bbox_0_1000 is not None else None
    is_degenerate_tb = (
        tb is not None and tb[0] <= 15 and tb[1] <= 15 and tb[2] >= 985 and tb[3] >= 985
    )
    if tb is not None and not is_degenerate_tb:
        tx1 = px1 + (tb[0] / 1000.0) * crop_w
        ty1 = py1 + (tb[1] / 1000.0) * crop_h
        tx2 = px1 + (tb[2] / 1000.0) * crop_w
        ty2 = py1 + (tb[3] / 1000.0) * crop_h
        tw = max(1.0, tx2 - tx1)
        th = max(1.0, ty2 - ty1)
        # Left-quarter hits both short left-aligned titles and full-width headlines
        raw_candidates.append((tx1 + tw * 0.25, ty1 + th * 0.50))
        raw_candidates.append((tx1 + tw * 0.50, ty1 + th * 0.50))
        raw_candidates.append((tx1 + tw * 0.12, ty1 + th * 0.50))
        if (tb[3] - tb[1]) >= 110:
            raw_candidates.append((tx1 + tw * 0.25, ty1 + th * 0.28))
            raw_candidates.append((tx1 + tw * 0.25, ty1 + th * 0.72))

    # Card-level fallbacks: upper-left title bands, header/timestamp, bottom comments bar
    raw_candidates.extend(
        [
            (px1 + crop_w * 0.22, py1 + min(crop_h * 0.16, 56.0)),
            (px1 + crop_w * 0.22, py1 + min(crop_h * 0.28, 96.0)),
            (px1 + crop_w * 0.42, py1 + min(crop_h * 0.10, 32.0)),
            (px1 + crop_w * 0.28, py2 - min(crop_h * 0.07, 20.0)),
        ]
    )

    points: list[tuple[int, int]] = []
    for rx, ry in raw_candidates:
        pt = _to_logical(rx, ry)
        if any(abs(pt[0] - ex) <= 6 and abs(pt[1] - ey) <= 6 for ex, ey in points):
            continue
        points.append(pt)
    return points


async def probe_post_link(
    surface: Any,
    frame: CapturedFrame,
    region_bbox_0_1000: tuple[int, int, int, int],
    title_bbox_0_1000: tuple[int, int, int, int] | None,
    *,
    platform: str = "reddit",
) -> str:
    """Probe native browser hover URLs across the post title/header, preferring permalinks."""
    if surface is None or not hasattr(surface, "probe_link_at"):
        return ""
    fallback_non_container = ""
    fallback_any = ""
    for lx, ly in build_link_probe_points(frame, region_bbox_0_1000, title_bbox_0_1000):
        try:
            u = await surface.probe_link_at(lx, ly)
        except Exception:  # noqa: BLE001
            u = ""
        if not u or not u.startswith(("http://", "https://")):
            continue
        if extract_post_id_from_url(u, platform=platform):
            return u
        if not fallback_any:
            fallback_any = u
        if not fallback_non_container and not _is_bare_container_url(u, platform):
            fallback_non_container = u
    return fallback_non_container or fallback_any


async def extract_post_from_region(
    vlm: VlmClient,
    frame: CapturedFrame,
    region: DetectedPostRegion,
    *,
    platform: str,
    source_name: str,
    surface=None,
    archive: TrajectoryArchive | None = None,
    screenshot_blob_path: str = "",
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
    question_prompt: str = EXTRACT_POST_QUESTION,
    use_adapter: bool = False,
) -> tuple[ExtractedPost | None, dict[str, Any]]:
    """Two-stage focused post extraction: PIL crop -> VLM OCR + PIL media crops."""
    raw_pil = frame.to_pil()
    px1, py1, px2, py2 = frame.grid_0_1000_to_raw_bbox(region.bbox_0_1000)
    if px2 - px1 < 24 or py2 - py1 < 24:
        return None, {"status": "skipped_tiny_crop"}

    post_crop = raw_pil.crop((px1, py1, px2, py2))
    crop_for_vlm = resize_for_vlm(post_crop, max_width=1024)
    msgs = build_question_messages(question_prompt, system_prompt=system_prompt)
    res = await vlm.generate(
        msgs,
        [crop_for_vlm],
        generation_params={"max_new_tokens": 512, "temperature": 0.0},
        use_adapter=use_adapter,
    )
    if res.get("status") != "success":
        return None, res

    parsed, _ = parse_extract_post(str(res.get("text", "")))
    if parsed is None:
        return None, res

    is_ad = bool(parsed.get("is_ad", False))
    author = str(parsed.get("author", "")).strip()
    ts_text = str(parsed.get("timestamp_text", "")).strip()
    vote_label = str(parsed.get("vote_count", "")).strip()
    vote_num = parsed.get("vote_count_num")
    title = str(parsed.get("title", "")).strip()
    body = str(parsed.get("body_text", "")).strip()
    if not (author or title or body):
        return None, res
    posted_at = "" if is_ad else parse_relative_posted_at(ts_text)

    # Crop embedded media purely via PIL from the post crop (zero JS/DOM).
    # Reject degenerate full-card [0,0,1000,1000] boxes when the detector already
    # localized tighter inner media regions inside the post.
    media_crops: list[MediaCrop] = []
    crop_w, crop_h = post_crop.size
    raw_media_boxes = parsed.get("media_bboxes") or []
    candidate_crop_boxes: list[tuple[int, int, int, int]] = []
    for mb in raw_media_boxes:
        cb = _coerce_bbox(mb)
        if cb is None:
            continue
        # Filter full-card echo boxes (>= 95% width AND >= 92% height of entire post card)
        if (cb[2] - cb[0]) >= 950 and (cb[3] - cb[1]) >= 920:
            continue
        candidate_crop_boxes.append(cb)

    # Fall back to tighter inner media boxes from detect_visible_posts if extractor returned none
    if not candidate_crop_boxes and region.media_bboxes_0_1000:
        rx1, ry1, rx2, ry2 = region.bbox_0_1000
        rw = max(1, rx2 - rx1)
        rh = max(1, ry2 - ry1)
        for mb in region.media_bboxes_0_1000:
            rel = _coerce_bbox(
                [
                    (mb[0] - rx1) / rw * 1000,
                    (mb[1] - ry1) / rh * 1000,
                    (mb[2] - rx1) / rw * 1000,
                    (mb[3] - ry1) / rh * 1000,
                ]
            )
            if rel is not None and not (
                (rel[2] - rel[0]) >= 950 and (rel[3] - rel[1]) >= 920
            ):
                candidate_crop_boxes.append(rel)

    for cb in candidate_crop_boxes:
        mx1 = max(0, min(crop_w, round(cb[0] / 1000.0 * crop_w)))
        my1 = max(0, min(crop_h, round(cb[1] / 1000.0 * crop_h)))
        mx2 = max(mx1 + 1, min(crop_w, round(cb[2] / 1000.0 * crop_w)))
        my2 = max(my1 + 1, min(crop_h, round(cb[3] / 1000.0 * crop_h)))
        if mx2 - mx1 < 24 or my2 - my1 < 24:
            continue
        sub = post_crop.crop((mx1, my1, mx2, my2))
        import io

        buf = io.BytesIO()
        sub.save(buf, format="PNG")
        sub_bytes = buf.getvalue()
        if archive is not None:
            mref = archive.save_blob(
                sub_bytes,
                ext="png",
                mime="image/png",
                width=sub.width,
                height=sub.height,
            )
            blob_path = mref["path"]
            sha = mref["hash"] or ""
        else:
            import hashlib

            blob_path = ""
            sha = hashlib.sha256(sub_bytes).hexdigest()
        # Map media bbox back to full-frame 0-1000 coordinates for overlay display
        fx1 = round((px1 + mx1) / float(frame.raw_width) * 1000)
        fy1 = round((py1 + my1) / float(frame.raw_height) * 1000)
        fx2 = round((px1 + mx2) / float(frame.raw_width) * 1000)
        fy2 = round((py1 + my2) / float(frame.raw_height) * 1000)
        media_crops.append(
            MediaCrop(
                bbox_0_1000=(fx1, fy1, fx2, fy2),
                pixel_bbox=(px1 + mx1, py1 + my1, px1 + mx2, py1 + my2),
                blob_path=blob_path,
                sha256=sha,
                width=sub.width,
                height=sub.height,
            )
        )

    # Optionally probe the native browser link-hover URL over the title/timestamp (zero JS/DOM)
    tb = _coerce_bbox(parsed.get("title_bbox"))
    probed_url = await probe_post_link(
        surface,
        frame,
        region.bbox_0_1000,
        tb,
        platform=platform,
    )

    post_id = extract_post_id_from_url(probed_url, platform=platform)
    post = ExtractedPost(
        post_key=compute_post_key(
            author, title, body, platform=platform, post_id=post_id
        ),
        platform=platform,
        source_name=source_name,
        author=author,
        timestamp_text=ts_text,
        title=title,
        body_text=body,
        url=probed_url,
        post_id=post_id,
        posted_at=posted_at,
        is_ad=is_ad,
        vote_count=vote_label,
        vote_count_num=vote_num,
        media_crops=media_crops,
        post_bbox_0_1000=region.bbox_0_1000,
        screenshot_sha256=frame.sha256,
        screenshot_blob_path=screenshot_blob_path,
    )
    return post, res


async def locate_element(
    vlm: VlmClient,
    frame: CapturedFrame,
    target_description: str,
    *,
    vlm_image: Image.Image | None = None,
    checkpoint_id: str | None = None,
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
    question_template: str | None = None,
    use_adapter: bool = False,
) -> tuple[tuple[int, int, int, int] | None, dict[str, Any]]:
    """Single-focus visual localization returning a 0..1000 xyxy bbox."""
    img = vlm_image if vlm_image is not None else resize_for_vlm(frame.to_pil())
    if question_template:
        question = question_template.format(target_description=target_description)
    else:
        question = (
            f"Locate the UI element matching: {target_description!r}.\n"
            'Reply JSON: {"bbox": [x1, y1, x2, y2], "found": true/false}'
        )
    res = await vlm.generate(
        build_question_messages(question, system_prompt=system_prompt),
        [img],
        generation_params={"max_new_tokens": 96, "temperature": 0.0},
        checkpoint_id=checkpoint_id,
        use_adapter=use_adapter,
    )
    if res.get("status") != "success":
        return None, res

    raw_text = str(res.get("text", ""))
    parsed = _extract_json_obj(raw_text)
    if parsed is not None:
        if parsed.get("found") is False:
            return None, res
        bbox = _coerce_bbox(parsed.get("bbox") or parsed.get("bbox_2d"))
        if bbox is not None:
            return bbox, res
    # Fallback to thesis's segment parser, strictly rejecting out-of-range pixel values
    fallback = parse_bbox_from_response(raw_text)
    if fallback is not None:
        x1, y1, x2, y2 = fallback
        if all(0 <= v <= 1000 for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
            return (x1, y1, x2, y2), res
    return None, res


async def plan_frame_action(
    vlm: VlmClient,
    frame: CapturedFrame,
    memory: CompactMemoryState,
    *,
    vlm_image: Image.Image | None = None,
    checkpoint_id: str | None = None,
    system_prompt: str = SHARED_VISUAL_SYSTEM_PROMPT,
    question_prompt: str = PLAN_FRAME_ACTION_QUESTION,
    use_adapter: bool = False,
    temperature: float = 0.0,
) -> tuple[FrameAction, dict[str, Any]]:
    """Step 6 (Row B): 1-frame KV-cached VLM steering planner given compact text memory."""
    img = vlm_image if vlm_image is not None else resize_for_vlm(frame.to_pil())
    full_question = f"{question_prompt}\n\n{memory.render_prompt_block()}"
    res = await vlm.generate(
        build_question_messages(full_question, system_prompt=system_prompt),
        [img],
        generation_params={"max_new_tokens": 180, "temperature": temperature},
        checkpoint_id=checkpoint_id,
        use_adapter=use_adapter,
    )
    if res.get("status") != "success":
        return (
            FrameAction(
                action="invalid",
                reason=f"VLM error: {res.get('error_message', 'unknown')}",
                raw_response=str(res),
                parse_ok=False,
            ),
            res,
        )

    raw_text = str(res.get("text", ""))
    parsed, valid = parse_plan_frame_action(raw_text)
    if parsed is None or not valid:
        err_reason = "Malformed or incomplete planner action JSON"
        raw_obj = _extract_json_obj(raw_text)
        if isinstance(raw_obj, dict):
            raw_act = str(raw_obj.get("action", "")).lower()
            if raw_act == "extract":
                raw_bb = raw_obj.get("bbox") or raw_obj.get("bbox_2d")
                if isinstance(raw_bb, (list, tuple)) and len(raw_bb) == 4:
                    try:
                        x1, y1, x2, y2 = (int(round(float(v))) for v in raw_bb)
                        if x2 <= x1 or y2 <= y1:
                            err_reason = (
                                f"Degenerate zero-area bbox [{x1},{y1},{x2},{y2}] "
                                "(y2<=y1 or x2<=x1) — do NOT extract here; scroll down instead."
                            )
                    except (TypeError, ValueError):
                        pass
            elif (
                raw_act == "scroll"
                and raw_obj.get("anchor_y") is not None
                and raw_obj.get("target_y") is not None
            ):
                try:
                    ay = max(0, min(1000, int(round(float(raw_obj["anchor_y"])))))
                    ty = max(0, min(1000, int(round(float(raw_obj["target_y"])))))
                    if abs(ay - ty) < 30:
                        err_reason = (
                            f"No-op scroll (|anchor_y={ay} - target_y={ty}| = {abs(ay - ty)} < 30 grid units) "
                            "— pick an anchor_y further down the screen (e.g. anchor_y>=350, target_y=80) to advance the feed."
                        )
                except (TypeError, ValueError):
                    pass
        return (
            FrameAction(
                action=str(parsed.get("action", "invalid")) if parsed else "invalid",
                reason=err_reason,
                raw_response=raw_text,
                parse_ok=False,
            ),
            res,
        )

    bb = parsed.get("bbox")
    pt = parsed.get("point")
    return (
        FrameAction(
            action=str(parsed["action"]),
            bbox_0_1000=tuple(bb) if bb else None,
            direction=str(parsed.get("direction", "down")),
            fraction=float(parsed.get("fraction", 0.40)),
            anchor_y_0_1000=parsed.get("anchor_y"),
            target_y_0_1000=parsed.get("target_y"),
            point_0_1000=tuple(pt) if pt else None,
            key=str(parsed.get("key", "")),
            reason=str(parsed.get("reason", "")),
            raw_response=raw_text,
            parse_ok=True,
        ),
        res,
    )

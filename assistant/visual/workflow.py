"""Composable visual-only workflow runner and concrete recipes.

Proves composability with two distinct workflows built from the same primitives:
1. ``FeedGatherWorkflow``: open feed -> KV-cached gate + post detection ->
   two-stage PIL crop extraction -> Curator/JSONL emit -> calibrated visual scroll.
2. ``NotificationsWorkflow``: open page -> gate -> locate & click notifications
   icon -> gate -> scroll & collect notification items.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assistant.visual.archive import TrajectoryArchive
from assistant.visual.curator_bridge import CuratorBridge
from assistant.visual.inspector import AgentVisionState
from assistant.visual.models import (
    CapturedFrame,
    ExtractedPost,
    PageState,
    PageStateAssessment,
    normalize_for_key,
)


def _is_duplicate_post(
    candidate: ExtractedPost,
    existing: list[ExtractedPost],
    seen_keys: set[str],
    *,
    jaccard_threshold: float = 0.55,
) -> bool:
    """Detect exact or fuzzy cross-scroll duplicate posts (e.g. clipped vs full view)."""
    if candidate.post_key in seen_keys:
        return True
    if candidate.post_id and any(
        prev.post_id and prev.post_id == candidate.post_id for prev in existing
    ):
        return True
    cand_toks = set(
        normalize_for_key(
            f"{candidate.author} {candidate.title} {candidate.body_text}"
        ).split()
    )
    if not cand_toks:
        return False
    for prev in existing:
        prev_toks = set(
            normalize_for_key(f"{prev.author} {prev.title} {prev.body_text}").split()
        )
        if not prev_toks:
            continue
        inter = len(cand_toks & prev_toks)
        smaller = min(len(cand_toks), len(prev_toks))
        union = len(cand_toks | prev_toks)
        # Catch both full-overlap (Jaccard) and clipped-subset containment
        if (union > 0 and inter / union >= jaccard_threshold) or (
            smaller >= 5 and inter / smaller >= 0.78
        ):
            return True
    return False


from assistant.visual.registry import PolicyVersion
from assistant.visual.scroll import CalibratedVisualScroller
from assistant.visual.steps import (
    GuardedSurface,
    HumanInterventionRequired,
    assess_page_state,
    build_shared_image_prefix,
    detect_visible_posts,
    extract_post_from_region,
    locate_element,
)
from assistant.visual.subtasks import (
    SHARED_VISUAL_SYSTEM_PROMPT,
    default_subtask_prompts,
    get_subtask_spec,
)
from assistant.visual.supervision import LiveSupervisionGate, replay_step_privileged
from assistant.visual.vlm_client import VlmClient, resize_for_vlm

log = logging.getLogger(__name__)


@dataclass
class WorkflowRunResult:
    workflow: str
    status: (
        str  # completed | paused_for_human | stalled | end_of_feed | max_steps | error
    )
    branch_name: str
    posts: list[ExtractedPost] = field(default_factory=list)
    steps_executed: int = 0
    kv_cache_hits: int = 0
    kv_cache_attempts: int = 0
    stop_reason: str = ""
    elapsed_s: float = 0.0

    def summary_dict(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow,
            "status": self.status,
            "branch_name": self.branch_name,
            "posts_collected": len(self.posts),
            "steps_executed": self.steps_executed,
            "kv_cache_hits": self.kv_cache_hits,
            "kv_cache_attempts": self.kv_cache_attempts,
            "stop_reason": self.stop_reason,
            "elapsed_s": round(self.elapsed_s, 2),
        }


class VisualWorkflowRunner:
    """Shared execution engine for composable visual-only workflows."""

    def __init__(
        self,
        *,
        surface,
        vlm: VlmClient,
        archive: TrajectoryArchive,
        bridge: CuratorBridge,
        vision_state: AgentVisionState | None = None,
        model_key: str = "gui_owl_1_5_4b",
        policy: PolicyVersion | None = None,
        supervision_gate: LiveSupervisionGate | None = None,
        interactive_human_resume: bool = False,
        human_resume_timeout_s: float = 300.0,
        use_kv_checkpoints: bool = True,
        max_vlm_width: int = 1280,
        pace_delay_s: float = 0.35,
    ) -> None:
        self.vlm = vlm
        self.archive = archive
        self.bridge = bridge
        self.vision_state = vision_state or AgentVisionState()
        self.policy = policy or PolicyVersion(
            version_id="v0001_baseline",
            parent_version_id=None,
            kind="baseline",
            model_key=model_key,
            adapter_name=None,
            system_prompt=SHARED_VISUAL_SYSTEM_PROMPT,
            subtask_prompts=default_subtask_prompts(),
            status="active",
        )
        self.model_key = policy.model_key if policy is not None else model_key
        self.supervision_gate = supervision_gate or LiveSupervisionGate(
            mode="off", vision_state=self.vision_state
        )
        self.interactive_human_resume = interactive_human_resume
        self.human_resume_timeout_s = human_resume_timeout_s
        self.use_kv_checkpoints = use_kv_checkpoints
        self.max_vlm_width = max_vlm_width
        self.pace_delay_s = pace_delay_s
        self._seq = 0
        self._kv_hits = 0
        self._kv_attempts = 0
        self.guarded = GuardedSurface(surface, reassess_fn=self._reassess_frame)

    @property
    def _use_adapter(self) -> bool:
        return bool(self.policy.adapter_name)

    def _reset_run_counters(self) -> None:
        self._seq = 0
        self._kv_hits = 0
        self._kv_attempts = 0

    async def _reassess_frame(self, frame: CapturedFrame) -> PageStateAssessment:
        """Fresh fail-closed reassessment triggered automatically if screen changed before input."""
        vlm_img = resize_for_vlm(frame.to_pil(), max_width=self.max_vlm_width)
        assessment, _ = await assess_page_state(
            self.vlm,
            frame,
            vlm_image=vlm_img,
            system_prompt=self.policy.system_prompt,
            question_prompt=self.policy.prompt_for("assess_page_state"),
            use_adapter=self._use_adapter,
        )
        return assessment

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    async def _prepare_frame_checkpoint(
        self, frame: CapturedFrame, cp_id: str
    ) -> tuple[Any, str | None]:
        vlm_img = resize_for_vlm(frame.to_pil(), max_width=self.max_vlm_width)
        if not self.use_kv_checkpoints:
            return vlm_img, None
        try:
            cp_res = await self.vlm.create_checkpoint(
                cp_id,
                build_shared_image_prefix(self.policy.system_prompt),
                [vlm_img],
                use_adapter=self._use_adapter,
            )
            if cp_res.get("status") == "ok" and cp_res.get("stored"):
                return vlm_img, cp_id
        except Exception as exc:  # noqa: BLE001
            log.debug("KV checkpoint create skipped: %s", exc)
        return vlm_img, None

    async def _gate_step(
        self,
        branch: str,
        run_id: str,
        frame: CapturedFrame,
        *,
        vlm_img: Any,
        cp_id: str | None,
    ) -> PageStateAssessment:
        shot_ref = self.archive.save_blob(
            frame.png_bytes,
            ext="png",
            width=frame.raw_width,
            height=frame.raw_height,
        )
        if cp_id:
            self._kv_attempts += 1
        gate_prompt = self.policy.prompt_for("assess_page_state")
        assessment, raw_res = await assess_page_state(
            self.vlm,
            frame,
            vlm_image=vlm_img,
            checkpoint_id=cp_id,
            system_prompt=self.policy.system_prompt,
            question_prompt=gate_prompt,
            use_adapter=self._use_adapter,
        )
        if raw_res.get("cache_hit"):
            self._kv_hits += 1

        self.guarded.record_assessment(frame, assessment)
        self.vision_state.update_frame(frame, assessment=assessment)
        seq = self._next_seq()
        ids = self.archive.record_step(
            branch,
            run_id=run_id,
            seq=seq,
            step_name="assess_page_state",
            prompt_text=gate_prompt,
            response_text=assessment.raw_response,
            tool_arguments={
                "checkpoint_id": cp_id,
                "policy_version": self.policy.version_id,
            },
            result_text=f"{assessment.state.value} ({assessment.confidence:.2f}): {assessment.reason}",
            is_error=not assessment.parse_ok,
            input_attachments=[shot_ref],
        )
        self.vision_state.add_step(
            {
                "seq": seq,
                "name": "assess_page_state",
                "summary": f"{assessment.state.value} ({assessment.confidence:.2f})",
                "target_id": ids.get("assistant_message_id", ""),
            }
        )
        return assessment

    async def _handle_human_pause(self, assessment: PageStateAssessment) -> bool:
        """Alert human; wait for resume if interactive, else stop cleanly."""
        self.guarded.invalidate_assessment()
        self.vision_state.raise_human_alert(assessment)
        if not self.interactive_human_resume:
            return False
        try:
            await asyncio.wait_for(
                self.vision_state.resume_event.wait(),
                timeout=self.human_resume_timeout_s,
            )
            return True
        except asyncio.TimeoutError:
            return False

    async def run_feed_gather(
        self,
        *,
        url: str,
        platform: str = "social",
        source_name: str = "feed",
        target_posts: int = 5,
        max_steps: int = 18,
    ) -> WorkflowRunResult:
        """Gather up to ``target_posts`` unique posts from a visual feed."""
        t0 = time.monotonic()
        self._reset_run_counters()
        self.vision_state.bind_loop(asyncio.get_running_loop())
        branch, req_id, run_id = self.archive.start_run_branch(
            workflow="feed_gather",
            model=self.model_key,
            external_id=url,
        )
        self.vision_state.workflow = "feed_gather"
        self.vision_state.branch = branch
        self.vision_state.model_key = self.model_key
        self.vision_state.status = "running"

        collected: list[ExtractedPost] = []
        seen_keys: set[str] = set()
        scroller = CalibratedVisualScroller()
        status = "max_steps"
        stop_reason = "Reached max_steps limit"
        loading_retries = 0
        modal_escape_attempts = 0
        cp_id = f"frame_{run_id[:8]}"

        try:
            await self.guarded.open_url(url)
            frame = await self.guarded.wait_visual_settle()

            for iteration in range(max_steps):
                if len(collected) >= target_posts:
                    status = "completed"
                    stop_reason = f"Collected target {len(collected)} posts"
                    break

                vlm_img, active_cp = await self._prepare_frame_checkpoint(frame, cp_id)
                assessment = await self._gate_step(
                    branch, run_id, frame, vlm_img=vlm_img, cp_id=active_cp
                )

                # Handle non-actionable states fail-closed
                if assessment.state == PageState.LOADING and loading_retries < 3:
                    loading_retries += 1
                    frame = await self.guarded.wait_visual_settle(
                        min_wait_s=1.0, max_wait_s=4.0
                    )
                    continue
                loading_retries = 0

                if (
                    assessment.state == PageState.END_OF_FEED
                    and assessment.confidence >= 0.6
                ):
                    status = "end_of_feed"
                    stop_reason = assessment.reason or "Positive end-of-feed detected"
                    break

                if not assessment.is_actionable():
                    resumed = await self._handle_human_pause(assessment)
                    if not resumed:
                        status = "paused_for_human"
                        stop_reason = f"Safety gate paused: {assessment.state.value} ({assessment.reason})"
                        break
                    # On human resume, always take a fresh capture and re-assess!
                    frame = await self.guarded.wait_visual_settle()
                    continue

                if assessment.state == PageState.MODAL_POPUP:
                    # Never blindly click suggested boxes on popups (could be cookie consent or overlay CAPTCHA).
                    # Try Escape up to 2 times only at high confidence; otherwise pause for human.
                    if assessment.confidence >= 0.80 and modal_escape_attempts < 2:
                        modal_escape_attempts += 1
                        await self.guarded.press_key("Escape")
                        frame = await self.guarded.wait_visual_settle()
                        continue
                    resumed = await self._handle_human_pause(assessment)
                    if not resumed:
                        status = "paused_for_human"
                        stop_reason = (
                            f"Modal popup requires human action ({assessment.reason})"
                        )
                        break
                    modal_escape_attempts = 0
                    frame = await self.guarded.wait_visual_settle()
                    continue

                # Step 2: Detect visible posts (reusing shared image KV checkpoint!)
                if active_cp:
                    self._kv_attempts += 1
                detect_prompt = self.policy.prompt_for("detect_visible_posts")
                regions, det_res = await detect_visible_posts(
                    self.vlm,
                    frame,
                    vlm_image=vlm_img,
                    checkpoint_id=active_cp,
                    system_prompt=self.policy.system_prompt,
                    question_prompt=detect_prompt,
                    use_adapter=self._use_adapter,
                )
                if det_res.get("cache_hit"):
                    self._kv_hits += 1

                shot_ref = self.archive.save_blob(
                    frame.png_bytes,
                    ext="png",
                    width=frame.raw_width,
                    height=frame.raw_height,
                )
                det_seq = self._next_seq()
                det_raw = str(det_res.get("text", ""))
                det_ids = self.archive.record_step(
                    branch,
                    run_id=run_id,
                    seq=det_seq,
                    step_name="detect_visible_posts",
                    prompt_text=detect_prompt,
                    response_text=det_raw,
                    tool_arguments={
                        "checkpoint_id": active_cp,
                        "cache_hit": det_res.get("cache_hit", False),
                        "policy_version": self.policy.version_id,
                    },
                    result_text=f"Detected {len(regions)} post regions",
                    input_attachments=[shot_ref],
                )
                self.vision_state.add_step(
                    {
                        "seq": det_seq,
                        "name": "detect_visible_posts",
                        "summary": f"{len(regions)} posts (kv_hit={det_res.get('cache_hit', False)})",
                        "target_id": det_ids.get("assistant_message_id", ""),
                    }
                )
                if self.supervision_gate.mode != "off":
                    det_spec = get_subtask_spec("detect_visible_posts")
                    det_parsed, _ = det_spec.parser(det_raw)
                    det_anoms = det_spec.anomaly_detector(det_parsed, det_raw, {})
                    shot_abs = self.archive.resolve_blob_path(shot_ref["path"])
                    dec = await self.supervision_gate.check_step(
                        branch=branch,
                        seq=det_seq,
                        subtask="detect_visible_posts",
                        image_path=str(shot_abs) if shot_abs else "",
                        crop_bbox_0_1000=None,
                        parsed_result=det_parsed,
                        anomalies=det_anoms,
                    )
                    if dec.action == "retry_privileged" and dec.privileged_hint:
                        await replay_step_privileged(
                            self.archive,
                            self.vlm,
                            branch,
                            det_seq,
                            privileged_hint=dec.privileged_hint,
                            mask_bbox_0_1000=dec.mask_bbox_0_1000,
                            policy=self.policy,
                        )

                # Step 3: Human-like framing & two-stage extraction
                # - Skip clipped_top tails of posts we already read; if an unseen post was
                #   overshot (only clipped_top at top of viewport), recover with a small scroll_up.
                # - Prefer framing a clipped_bottom post cleanly at the top before extracting it,
                #   rather than extracting a half-visible card and overshooting past it.
                all_media_boxes: list[tuple[int, int, int, int]] = []
                lowest_processed_y2_raw = 0
                next_clipped_bottom_y1_raw: int | None = None
                top_clearance_px = max(72.0, frame.raw_height * 0.10)
                extracted_any_this_frame = False
                clipped_top_only_tail_y2_raw = 0

                for reg in regions:
                    if len(collected) >= target_posts:
                        break
                    px1, py1, px2, py2 = frame.grid_0_1000_to_raw_bbox(reg.bbox_0_1000)

                    # Clipped at the bottom: if it's NOT already the sole tall post occupying the top,
                    # frame its header cleanly below the nav bar on the next scroll instead of cutting it off.
                    is_bottom_clipped = (
                        reg.completeness == "clipped_bottom"
                        or reg.bbox_0_1000[3] >= 985
                    )
                    if is_bottom_clipped and reg.bbox_0_1000[1] > 180:
                        if next_clipped_bottom_y1_raw is None:
                            next_clipped_bottom_y1_raw = py1
                        continue

                    # Clipped at the top (header scrolled past nav bar): skip fragments of already-read posts
                    if reg.completeness == "clipped_top":
                        clipped_top_only_tail_y2_raw = max(
                            clipped_top_only_tail_y2_raw, py2
                        )
                        continue

                    extract_prompt = self.policy.prompt_for("extract_post")
                    post, ext_res = await extract_post_from_region(
                        self.vlm,
                        frame,
                        reg,
                        platform=platform,
                        source_name=source_name,
                        surface=self.guarded,
                        archive=self.archive,
                        screenshot_blob_path=shot_ref["path"],
                        system_prompt=self.policy.system_prompt,
                        question_prompt=extract_prompt,
                        use_adapter=self._use_adapter,
                    )
                    if post is None:
                        continue
                    lowest_processed_y2_raw = max(lowest_processed_y2_raw, py2)
                    if _is_duplicate_post(post, collected, seen_keys):
                        continue

                    ext_seq = self._next_seq()
                    ext_raw = str(ext_res.get("text", ""))
                    ext_ids = self.archive.record_step(
                        branch,
                        run_id=run_id,
                        seq=ext_seq,
                        step_name="extract_post",
                        prompt_text=extract_prompt,
                        response_text=ext_raw,
                        tool_arguments={
                            "post_bbox": list(reg.bbox_0_1000),
                            "policy_version": self.policy.version_id,
                        },
                        result_text=(
                            f"author={post.author!r} ad={post.is_ad} votes={post.vote_count!r} "
                            f"id={post.post_id or post.post_key} media={len(post.media_crops)}"
                        ),
                        input_attachments=[shot_ref],
                    )
                    skip_post = False
                    if self.supervision_gate.mode != "off":
                        ext_spec = get_subtask_spec("extract_post")
                        ext_parsed, _ = ext_spec.parser(ext_raw)
                        ext_anoms = ext_spec.anomaly_detector(ext_parsed, ext_raw, {})
                        shot_abs = self.archive.resolve_blob_path(shot_ref["path"])
                        dec = await self.supervision_gate.check_step(
                            branch=branch,
                            seq=ext_seq,
                            subtask="extract_post",
                            image_path=str(shot_abs) if shot_abs else "",
                            crop_bbox_0_1000=reg.bbox_0_1000,
                            parsed_result=ext_parsed,
                            anomalies=ext_anoms,
                        )
                        if dec.action == "reject_skip":
                            skip_post = True
                            if ext_ids.get("assistant_message_id"):
                                self.archive.record_review(
                                    branch,
                                    target_id=ext_ids["assistant_message_id"],
                                    verdict="error",
                                    correction=dec.note
                                    or "Rejected by live supervisor",
                                    reward=0.0,
                                )
                        elif dec.action == "retry_privileged" and dec.privileged_hint:
                            rep = await replay_step_privileged(
                                self.archive,
                                self.vlm,
                                branch,
                                ext_seq,
                                privileged_hint=dec.privileged_hint,
                                mask_bbox_0_1000=dec.mask_bbox_0_1000,
                                policy=self.policy,
                            )
                            priv_p = rep["privileged"].get("parsed")
                            if rep["privileged"]["passed"] and isinstance(priv_p, dict):
                                post.author = str(priv_p.get("author", post.author))
                                post.timestamp_text = str(
                                    priv_p.get("timestamp_text", post.timestamp_text)
                                )
                                post.title = str(priv_p.get("title", post.title))
                                post.body_text = str(
                                    priv_p.get("body_text", post.body_text)
                                )
                    if skip_post:
                        continue

                    seen_keys.add(post.post_key)
                    collected.append(post)
                    extracted_any_this_frame = True
                    for mc in post.media_crops:
                        all_media_boxes.append(mc.bbox_0_1000)

                    await self.bridge.emit_post(post, blob_root=self.archive.blobs_dir)
                    self.vision_state.add_post(post)

                self.vision_state.update_frame(
                    frame,
                    assessment=assessment,
                    regions=regions,
                    media_boxes=all_media_boxes,
                )

                if len(collected) >= target_posts:
                    status = "completed"
                    stop_reason = f"Collected target {len(collected)} posts"
                    break

                # Step 4: Human-like target-framed scroll (bounded <= 45% viewport for overlap & no overshoot)
                # Priority:
                #   1. If an unseen clipped_bottom post starts at y1, scroll just (y1 - top_clearance)
                #      so its header lands cleanly below the top nav bar.
                #   2. Else if we finished posts down to y2, advance past y2 - top_clearance (capped).
                #   3. Else if only a clipped_top tail remained, advance past its bottom.
                #   4. Else gentle default overlapping step (38% viewport height).
                if next_clipped_bottom_y1_raw is not None:
                    desired_px: float | None = max(
                        120.0, next_clipped_bottom_y1_raw - top_clearance_px
                    )
                    scroll_intent = "frame_next_post"
                elif lowest_processed_y2_raw > top_clearance_px + 80:
                    desired_px = max(160.0, lowest_processed_y2_raw - top_clearance_px)
                    scroll_intent = "advance_past_read"
                elif clipped_top_only_tail_y2_raw > top_clearance_px + 40:
                    desired_px = max(
                        140.0, clipped_top_only_tail_y2_raw - top_clearance_px
                    )
                    scroll_intent = "clear_clipped_tail"
                else:
                    desired_px = (
                        frame.raw_height * 0.38 if scroller.calibrated else None
                    )
                    scroll_intent = "explore_next"

                if self.pace_delay_s > 0:
                    await asyncio.sleep(self.pace_delay_s)

                scroll_out = await scroller.scroll_down(
                    self.guarded, frame, desired_px=desired_px
                )
                frame = scroll_out.frame_after
                self.vision_state.update_frame(
                    frame, scroll_estimate=scroll_out.estimate
                )
                sc_seq = self._next_seq()
                self.archive.record_step(
                    branch,
                    run_id=run_id,
                    seq=sc_seq,
                    step_name="visual_scroll",
                    tool_arguments={
                        "intent": scroll_intent,
                        "desired_px": (
                            round(desired_px, 1) if desired_px is not None else None
                        ),
                        "requested_delta_y": scroll_out.requested_delta_y,
                        "px_per_unit": scroll_out.calibrated_px_per_unit,
                    },
                    result_text=(
                        f"{scroll_out.estimate.status} dy={scroll_out.estimate.dy_px}px "
                        f"(bands={scroll_out.estimate.band_agreement}/{scroll_out.estimate.bands_tested})"
                    ),
                )
                if scroll_out.stalled:
                    status = "stalled"
                    stop_reason = "Scroll stalled across consecutive attempts"
                    break

        except HumanInterventionRequired as exc:
            status = "paused_for_human"
            stop_reason = str(exc)
            self.vision_state.raise_human_alert(exc.assessment)
        except Exception as exc:  # noqa: BLE001
            log.error("FeedGatherWorkflow failed: %s", exc, exc_info=True)
            status = "error"
            stop_reason = str(exc)
        finally:
            if self.use_kv_checkpoints:
                try:
                    await self.vlm.delete_checkpoint(cp_id)
                except Exception:  # noqa: BLE001
                    pass
            elapsed = time.monotonic() - t0
            self.vision_state.status = status
            self.archive.finish_run(
                branch,
                request_id=req_id,
                run_id=run_id,
                status="done" if status == "completed" else status,
                metrics={
                    "posts_collected": len(collected),
                    "steps_executed": self._seq,
                    "kv_cache_hits": self._kv_hits,
                    "kv_cache_attempts": self._kv_attempts,
                    "elapsed_s": round(elapsed, 2),
                    "policy_version": self.policy.version_id,
                    "adapter_name": self.policy.adapter_name,
                },
                error=stop_reason if status in ("error", "paused_for_human") else None,
            )

        return WorkflowRunResult(
            workflow="feed_gather",
            status=status,
            branch_name=branch,
            posts=collected,
            steps_executed=self._seq,
            kv_cache_hits=self._kv_hits,
            kv_cache_attempts=self._kv_attempts,
            stop_reason=stop_reason,
            elapsed_s=time.monotonic() - t0,
        )

    async def run_notifications_gather(
        self,
        *,
        url: str,
        nav_target_description: str = "Notifications bell icon or Notifications button",
        platform: str = "social",
        target_items: int = 5,
        max_steps: int = 12,
    ) -> WorkflowRunResult:
        """Second composable workflow: locate & click notifications button -> gather items."""
        t0 = time.monotonic()
        self._reset_run_counters()
        self.vision_state.bind_loop(asyncio.get_running_loop())
        branch, req_id, run_id = self.archive.start_run_branch(
            workflow="notifications_gather",
            model=self.model_key,
            external_id=url,
        )
        self.vision_state.workflow = "notifications_gather"
        self.vision_state.branch = branch
        self.vision_state.model_key = self.model_key
        self.vision_state.status = "running"

        cp_id = f"notif_{run_id[:8]}"
        status = "error"
        stop_reason = ""
        collected: list[ExtractedPost] = []
        try:
            await self.guarded.open_url(url)
            frame = await self.guarded.wait_visual_settle()
            vlm_img, active_cp = await self._prepare_frame_checkpoint(frame, cp_id)
            assessment = await self._gate_step(
                branch, run_id, frame, vlm_img=vlm_img, cp_id=active_cp
            )
            if not assessment.is_actionable():
                self.vision_state.raise_human_alert(assessment)
                status = "paused_for_human"
                stop_reason = assessment.reason
                return WorkflowRunResult(
                    workflow="notifications_gather",
                    status=status,
                    branch_name=branch,
                    steps_executed=self._seq,
                    stop_reason=stop_reason,
                    elapsed_s=time.monotonic() - t0,
                )

            if active_cp:
                self._kv_attempts += 1
            bbox, loc_res = await locate_element(
                self.vlm,
                frame,
                nav_target_description,
                vlm_image=vlm_img,
                checkpoint_id=active_cp,
            )
            if loc_res.get("cache_hit"):
                self._kv_hits += 1
            if bbox is None:
                status = "error"
                stop_reason = f"Could not locate {nav_target_description!r}"
                return WorkflowRunResult(
                    workflow="notifications_gather",
                    status=status,
                    branch_name=branch,
                    steps_executed=self._seq,
                    stop_reason=stop_reason,
                    elapsed_s=time.monotonic() - t0,
                )

            cx, cy = frame.grid_0_1000_to_logical_point(
                (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
            )
            await self.guarded.click(cx, cy)
            frame = await self.guarded.wait_visual_settle()

            # Reuse detect + extract on the opened notifications panel/page
            vlm_img2, active_cp2 = await self._prepare_frame_checkpoint(
                frame, f"{cp_id}_2"
            )
            assessment2 = await self._gate_step(
                branch, run_id, frame, vlm_img=vlm_img2, cp_id=active_cp2
            )
            if not assessment2.is_actionable():
                self.vision_state.raise_human_alert(assessment2)
                status = "paused_for_human"
                stop_reason = assessment2.reason
                return WorkflowRunResult(
                    workflow="notifications_gather",
                    status=status,
                    branch_name=branch,
                    steps_executed=self._seq,
                    stop_reason=stop_reason,
                    elapsed_s=time.monotonic() - t0,
                )

            regions, _ = await detect_visible_posts(
                self.vlm, frame, vlm_image=vlm_img2, checkpoint_id=active_cp2
            )
            shot_ref = self.archive.save_blob(
                frame.png_bytes,
                ext="png",
                width=frame.raw_width,
                height=frame.raw_height,
            )
            seen: set[str] = set()
            for reg in regions[:target_items]:
                post, _ = await extract_post_from_region(
                    self.vlm,
                    frame,
                    reg,
                    platform=platform,
                    source_name="notifications",
                    archive=self.archive,
                    screenshot_blob_path=shot_ref["path"],
                )
                if post and not _is_duplicate_post(post, collected, seen):
                    seen.add(post.post_key)
                    collected.append(post)
                    await self.bridge.emit_post(post, blob_root=self.archive.blobs_dir)

            status = "completed"
            stop_reason = f"Collected {len(collected)} notifications"
            return WorkflowRunResult(
                workflow="notifications_gather",
                status=status,
                branch_name=branch,
                posts=collected,
                steps_executed=self._seq,
                kv_cache_hits=self._kv_hits,
                kv_cache_attempts=self._kv_attempts,
                stop_reason=stop_reason,
                elapsed_s=time.monotonic() - t0,
            )
        except HumanInterventionRequired as exc:
            status = "paused_for_human"
            stop_reason = str(exc)
            self.vision_state.raise_human_alert(exc.assessment)
            return WorkflowRunResult(
                workflow="notifications_gather",
                status=status,
                branch_name=branch,
                posts=collected,
                steps_executed=self._seq,
                kv_cache_hits=self._kv_hits,
                kv_cache_attempts=self._kv_attempts,
                stop_reason=stop_reason,
                elapsed_s=time.monotonic() - t0,
            )
        finally:
            for cid in (cp_id, f"{cp_id}_2"):
                try:
                    await self.vlm.delete_checkpoint(cid)
                except Exception:  # noqa: BLE001
                    pass
            self.vision_state.status = status
            self.archive.finish_run(
                branch,
                request_id=req_id,
                run_id=run_id,
                status="done" if status == "completed" else status,
                metrics={
                    "posts_collected": len(collected),
                    "steps_executed": self._seq,
                },
                error=stop_reason if status in ("error", "paused_for_human") else None,
            )

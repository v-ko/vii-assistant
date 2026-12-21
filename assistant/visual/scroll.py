"""Purely-visual multi-band scroll calibration and displacement estimation.

Measures vertical scroll distance solely from consecutive viewport screenshots
(zero DOM/JS). Uses multiple textured horizontal bands in the central feed
column, rejects uniform/low-texture bands and ambiguous repeating-card matches
via peak-to-second-peak margin, and requires cross-band consensus.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from assistant.visual.models import CapturedFrame, ScrollEstimate

log = logging.getLogger(__name__)


def _to_gray(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def frame_pixel_diff(frame_a: CapturedFrame, frame_b: CapturedFrame) -> float:
    """Normalized mean absolute pixel difference in [0.0, 1.0]."""
    if frame_a.sha256 == frame_b.sha256:
        return 0.0
    a = np.asarray(frame_a.to_pil(), dtype=np.float32)
    b = np.asarray(frame_b.to_pil(), dtype=np.float32)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.mean(np.abs(a - b)) / 255.0)


def is_blank_or_uniform_frame(frame: CapturedFrame, *, min_std: float = 4.0) -> bool:
    """Detect solid white/black/blank frames before trusting VLM or dispatching input."""
    gray = _to_gray(frame.to_pil())
    return float(np.std(gray)) < min_std


def estimate_vertical_scroll_px(
    before_img: Image.Image,
    after_img: Image.Image,
    *,
    feed_x_range: tuple[float, float] = (0.18, 0.82),
    header_margin: float = 0.14,
    footer_margin: float = 0.10,
    num_bands: int = 4,
    band_height_ratio: float = 0.10,
    min_band_std: float = 12.0,
    min_peak_corr: float = 0.62,
    min_peak_margin: float = 0.06,
    consensus_tol_px: float = 8.0,
) -> ScrollEstimate:
    """Estimate downward scroll distance ``dy_px`` from two screenshots.

    ``dy_px > 0`` means content moved UP on screen (the viewport scrolled DOWN).
    """
    g_before = _to_gray(before_img)
    g_after = _to_gray(after_img)
    if g_before.shape != g_after.shape:
        g_after = cv2.resize(
            g_after,
            (g_before.shape[1], g_before.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    h, w = g_before.shape
    x1 = max(0, int(w * feed_x_range[0]))
    x2 = min(w, int(w * feed_x_range[1]))
    y_top = max(0, int(h * header_margin))
    y_bot = min(h, int(h * (1.0 - footer_margin)))
    if x2 - x1 < 40 or y_bot - y_top < 80:
        return ScrollEstimate(0.0, 0.0, "uncertain", 0, 0, 0.0)

    band_h = max(28, min(96, int(h * band_height_ratio)))
    usable_h = (y_bot - y_top) - band_h
    if usable_h <= 0:
        return ScrollEstimate(0.0, 0.0, "uncertain", 0, 0, 0.0)

    # Search column in after_img covers the full non-header/footer vertical span
    # (allow content to have scrolled all the way up toward the top margin).
    search_top = max(0, int(h * 0.04))
    search_bot = min(h, int(h * 0.96))
    search_strip = g_after[search_top:search_bot, x1:x2]

    # Sample candidate bands across the middle-to-lower feed (bands near the
    # bottom of before_img survive larger downward scrolls into after_img!).
    ys = np.linspace(y_top + int(usable_h * 0.25), y_bot - band_h, num_bands)
    band_results: list[tuple[float, float, float]] = []  # (dy_px, corr, margin)
    bands_tested = 0

    for y_raw in ys:
        yb = int(round(y_raw))
        tpl = g_before[yb : yb + band_h, x1:x2]
        if float(np.std(tpl)) < min_band_std:
            continue
        bands_tested += 1
        if search_strip.shape[0] < tpl.shape[0] or search_strip.shape[1] < tpl.shape[1]:
            continue

        res = cv2.matchTemplate(search_strip, tpl, cv2.TM_CCOEFF_NORMED)
        # res shape is (H_search - band_h + 1, 1)
        col = res[:, 0]
        if col.size == 0:
            continue
        best_idx = int(np.argmax(col))
        best_corr = float(col[best_idx])
        if not math.isfinite(best_corr) or best_corr < min_peak_corr:
            continue

        # Suppress ±14 px neighborhood around best peak to measure ambiguity
        masked = col.copy()
        lo = max(0, best_idx - 14)
        hi = min(col.size, best_idx + 15)
        masked[lo:hi] = -1.0
        second_corr = float(np.max(masked)) if masked.size > 0 else -1.0
        margin = best_corr - max(0.0, second_corr)

        # Even if a scroll moved 0px, a sticky-free textured band has sharp margin.
        if margin < min_peak_margin:
            continue

        matched_y_after = search_top + best_idx
        dy_px = float(yb - matched_y_after)
        band_results.append((dy_px, best_corr, margin))

    if not band_results:
        # Check if images are literally near-identical in the feed column
        col_diff = float(
            np.mean(
                np.abs(
                    g_before[y_top:y_bot, x1:x2].astype(np.float32)
                    - g_after[y_top:y_bot, x1:x2].astype(np.float32)
                )
            )
            / 255.0
        )
        if col_diff < 0.004:
            return ScrollEstimate(
                0.0, 0.95, "stationary", bands_tested, bands_tested, 1.0
            )
        return ScrollEstimate(0.0, 0.0, "uncertain", 0, bands_tested, 0.0)

    # Find largest consensus cluster of dy_px estimates within consensus_tol_px
    best_cluster: list[tuple[float, float, float]] = []
    for anchor_dy, _, _ in band_results:
        cluster = [r for r in band_results if abs(r[0] - anchor_dy) <= consensus_tol_px]
        if len(cluster) > len(best_cluster) or (
            len(cluster) == len(best_cluster)
            and sum(r[1] for r in cluster) > sum(r[1] for r in best_cluster)
        ):
            best_cluster = cluster

    # Require >=2 bands agreeing when >=2 bands had matches; reject split disagreement
    if len(band_results) >= 2 and len(best_cluster) < 2:
        return ScrollEstimate(
            0.0,
            0.2,
            "uncertain",
            len(best_cluster),
            bands_tested,
            float(np.mean([r[2] for r in band_results])),
        )

    median_dy = float(np.median([r[0] for r in best_cluster]))
    mean_corr = float(np.mean([r[1] for r in best_cluster]))
    mean_margin = float(np.mean([r[2] for r in best_cluster]))
    status = "stationary" if abs(median_dy) < 8.0 else "moved"
    return ScrollEstimate(
        dy_px=round(median_dy, 1),
        confidence=round(mean_corr, 4),
        status=status,
        band_agreement=len(best_cluster),
        bands_tested=bands_tested,
        peak_margin=round(mean_margin, 4),
    )


@dataclass
class ScrollStepOutcome:
    frame_after: CapturedFrame
    estimate: ScrollEstimate
    requested_delta_y: int
    stalled: bool
    calibrated_px_per_unit: float


class CalibratedVisualScroller:
    """Maintains empirical scroll-speed calibration across a workflow run."""

    def __init__(
        self,
        *,
        initial_px_per_unit: float = 1.0,
        probe_delta_y: int = -240,
        min_delta_y: int = 80,
        max_delta_y: int = 960,
        max_step_viewport_ratio: float = 0.45,
        max_measurable_substep_ratio: float = 0.42,
        stall_threshold: int = 2,
    ) -> None:
        self.px_per_unit: float = initial_px_per_unit
        self.calibrated: bool = False
        self.probe_delta_y: int = probe_delta_y
        self.min_delta_y: int = min_delta_y
        self.max_delta_y: int = max_delta_y
        self.max_step_viewport_ratio: float = max_step_viewport_ratio
        self.max_measurable_substep_ratio: float = max_measurable_substep_ratio
        self.stall_threshold: int = stall_threshold
        self.consecutive_stationary: int = 0
        self.total_scrolled_px: float = 0.0

    def _update_calibration(self, delta_y: int, est: ScrollEstimate) -> None:
        # delta_y < 0 scrolls down (expected dy_px > 0); delta_y > 0 scrolls up (dy_px < 0)
        expected_sign = 1.0 if delta_y < 0 else -1.0
        signed_progress = est.dy_px * expected_sign
        if est.status == "moved" and signed_progress > 15.0 and abs(delta_y) > 0:
            observed = signed_progress / float(abs(delta_y))
            if 0.05 <= observed <= 10.0:
                if not self.calibrated:
                    self.px_per_unit = observed
                    self.calibrated = True
                else:
                    self.px_per_unit = 0.65 * self.px_per_unit + 0.35 * observed
            self.consecutive_stationary = 0
            self.total_scrolled_px += est.dy_px
        elif est.status == "stationary":
            self.consecutive_stationary += 1
        # On "uncertain", do not corrupt px_per_unit or assume end-of-feed

    def compute_delta_for_px(
        self, desired_px: float, *, direction: int = -1, viewport_h: int | None = None
    ) -> int:
        """Convert desired pixel shift into wheel units, capped to a human-like step.

        ``direction = -1`` scrolls down; ``direction = +1`` scrolls up.
        """
        capped_px = abs(desired_px)
        if viewport_h is not None and viewport_h > 0:
            capped_px = min(capped_px, viewport_h * self.max_step_viewport_ratio)
        raw_units = capped_px / max(0.1, self.px_per_unit)
        clamped = max(self.min_delta_y, min(self.max_delta_y, int(round(raw_units))))
        return -clamped if direction < 0 else clamped

    async def _scroll_signed(
        self,
        surface,
        frame_before: CapturedFrame,
        *,
        delta_y: int,
        safe_x_ratio: float = 0.50,
        safe_y_ratio: float = 0.55,
    ) -> ScrollStepOutcome:
        lx = int(round(frame_before.logical_width * safe_x_ratio))
        ly = int(round(frame_before.logical_height * safe_y_ratio))
        steps = max(2, min(8, abs(delta_y) // 90))
        await surface.scroll(lx, ly, delta_y, steps=steps)
        frame_after = await surface.wait_visual_settle()
        est = estimate_vertical_scroll_px(frame_before.to_pil(), frame_after.to_pil())
        self._update_calibration(delta_y, est)
        stalled = self.consecutive_stationary >= self.stall_threshold
        log.info(
            "Scroll delta_y=%d -> est=%s (px_per_unit=%.2f, stalled=%s)",
            delta_y,
            est,
            self.px_per_unit,
            stalled,
        )
        return ScrollStepOutcome(
            frame_after=frame_after,
            estimate=est,
            requested_delta_y=delta_y,
            stalled=stalled,
            calibrated_px_per_unit=round(self.px_per_unit, 3),
        )

    async def _scroll_measured_distance(
        self,
        surface,
        frame_before: CapturedFrame,
        *,
        desired_px: float,
        direction: int,
        safe_x_ratio: float = 0.50,
        safe_y_ratio: float = 0.55,
        max_substeps: int = 4,
    ) -> ScrollStepOutcome:
        """Scroll by ``desired_px`` while decomposing large jumps into OpenCV-measurable sub-steps.

        ``estimate_vertical_scroll_px`` requires overlapping horizontal bands between consecutive
        frames; single-shot jumps >~45% of viewport height push bands off-screen and falsely
        report ``uncertain dy=0px``. Splitting large requests into <= ``max_measurable_substep_ratio``
        sub-steps preserves 4-band visual odometry, refines ``px_per_unit`` on each sub-step,
        and returns the exact cumulative displacement.
        """
        viewport_h = max(1, frame_before.raw_height)
        target_total_px = min(
            abs(desired_px), viewport_h * self.max_step_viewport_ratio
        )
        substep_cap_px = max(80.0, viewport_h * self.max_measurable_substep_ratio)

        # Single-shot fast path when the desired displacement fits within measurable overlap.
        if target_total_px <= substep_cap_px + 1.0:
            delta_y = self.compute_delta_for_px(
                target_total_px, direction=direction, viewport_h=viewport_h
            )
            return await self._scroll_signed(
                surface,
                frame_before,
                delta_y=delta_y,
                safe_x_ratio=safe_x_ratio,
                safe_y_ratio=safe_y_ratio,
            )

        expected_sign = 1.0 if direction < 0 else -1.0
        cur_frame = frame_before
        cumulative_dy = 0.0
        cumulative_delta_y = 0
        sub_outcomes: list[ScrollStepOutcome] = []

        for sub_idx in range(max_substeps):
            remaining_px = target_total_px - (cumulative_dy * expected_sign)
            if remaining_px < 18.0:
                break
            remaining_slots = max_substeps - sub_idx
            # Divide remaining evenly when it fits in 2+ equal measurable chunks
            chunk_px = min(
                substep_cap_px,
                (
                    remaining_px
                    if remaining_px <= substep_cap_px
                    else remaining_px / max(2, math.ceil(remaining_px / substep_cap_px))
                ),
            )
            if remaining_slots == 1:
                chunk_px = min(substep_cap_px, remaining_px)

            delta_y = self.compute_delta_for_px(
                chunk_px, direction=direction, viewport_h=viewport_h
            )
            sub_out = await self._scroll_signed(
                surface,
                cur_frame,
                delta_y=delta_y,
                safe_x_ratio=safe_x_ratio,
                safe_y_ratio=safe_y_ratio,
            )
            sub_outcomes.append(sub_out)
            cur_frame = sub_out.frame_after
            cumulative_delta_y += sub_out.requested_delta_y
            cumulative_dy += sub_out.estimate.dy_px

            # Stop immediately if the page genuinely stopped moving or stalled.
            if sub_out.estimate.status == "stationary" or sub_out.stalled:
                break
            # If a sub-step was uncertain, stop instead of blindly over-scrolling.
            if sub_out.estimate.status == "uncertain":
                break

        if len(sub_outcomes) == 1:
            return sub_outcomes[0]

        moved_subs = [o for o in sub_outcomes if o.estimate.status == "moved"]
        last_out = sub_outcomes[-1]
        if moved_subs:
            agg_status = "moved" if abs(cumulative_dy) >= 8.0 else "stationary"
            agg_conf = round(
                float(sum(o.estimate.confidence for o in moved_subs) / len(moved_subs)),
                4,
            )
            agg_agree = min(o.estimate.band_agreement for o in moved_subs)
            agg_tested = max(o.estimate.bands_tested for o in moved_subs)
            agg_margin = round(
                float(
                    sum(o.estimate.peak_margin for o in moved_subs) / len(moved_subs)
                ),
                4,
            )
            agg_stalled = False
        else:
            agg_status = last_out.estimate.status
            agg_conf = last_out.estimate.confidence
            agg_agree = last_out.estimate.band_agreement
            agg_tested = last_out.estimate.bands_tested
            agg_margin = last_out.estimate.peak_margin
            agg_stalled = last_out.stalled

        agg_est = ScrollEstimate(
            dy_px=round(cumulative_dy, 1),
            confidence=agg_conf,
            status=agg_status,
            band_agreement=agg_agree,
            bands_tested=agg_tested,
            peak_margin=agg_margin,
        )
        log.info(
            "Composite scroll (%d sub-steps, total_delta_y=%d, target=%.0fpx) -> est=%s (px_per_unit=%.2f)",
            len(sub_outcomes),
            cumulative_delta_y,
            target_total_px,
            agg_est,
            self.px_per_unit,
        )
        return ScrollStepOutcome(
            frame_after=cur_frame,
            estimate=agg_est,
            requested_delta_y=cumulative_delta_y,
            stalled=agg_stalled,
            calibrated_px_per_unit=round(self.px_per_unit, 3),
        )

    async def scroll_down(
        self,
        surface,
        frame_before: CapturedFrame,
        *,
        desired_px: float | None = None,
        safe_x_ratio: float = 0.50,
        safe_y_ratio: float = 0.55,
    ) -> ScrollStepOutcome:
        """Scroll downward by ``desired_px`` (decomposing large moves into measurable sub-steps)."""
        if not self.calibrated and desired_px is None:
            return await self._scroll_signed(
                surface,
                frame_before,
                delta_y=self.probe_delta_y,
                safe_x_ratio=safe_x_ratio,
                safe_y_ratio=safe_y_ratio,
            )
        target_px = (
            desired_px
            if desired_px is not None
            else frame_before.raw_height * self.max_step_viewport_ratio
        )
        return await self._scroll_measured_distance(
            surface,
            frame_before,
            desired_px=target_px,
            direction=-1,
            safe_x_ratio=safe_x_ratio,
            safe_y_ratio=safe_y_ratio,
        )

    async def scroll_up(
        self,
        surface,
        frame_before: CapturedFrame,
        *,
        desired_px: float = 200.0,
        safe_x_ratio: float = 0.50,
        safe_y_ratio: float = 0.55,
    ) -> ScrollStepOutcome:
        """Upward scroll correction (also decomposed if larger than measurable band overlap)."""
        return await self._scroll_measured_distance(
            surface,
            frame_before,
            desired_px=desired_px,
            direction=+1,
            safe_x_ratio=safe_x_ratio,
            safe_y_ratio=safe_y_ratio,
        )

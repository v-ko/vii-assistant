"""Visually enriched privileged context builder (GUI-SD Gaussian soft mask).

Constructs the privileged model's input by highlighting the target ground-truth
region with a smooth Gaussian soft mask and subtle border—delivering rich visual
guidance WITHOUT leaking raw numeric coordinate digits in text (which causes
distillation-to-SFT collapse).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def build_gaussian_soft_mask_image(
    image: Image.Image,
    gt_bbox_0_1000: tuple[int, int, int, int],
    *,
    bg_fade: float = 0.28,
    blur_radius: float = 4.0,
    draw_outline: bool = True,
) -> Image.Image:
    """Apply a GUI-SD style Gaussian soft mask focused on ``gt_bbox_0_1000``.

    Inside the target bbox, pixels retain 100% sharpness and brightness; outside,
    pixels smoothly fade toward a darkened blurred background according to a 2D
    Gaussian falloff from the box boundary.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    x1 = max(0, min(w - 1, round(gt_bbox_0_1000[0] / 1000.0 * w)))
    y1 = max(0, min(h - 1, round(gt_bbox_0_1000[1] / 1000.0 * h)))
    x2 = max(x1 + 1, min(w, round(gt_bbox_0_1000[2] / 1000.0 * w)))
    y2 = max(y1 + 1, min(h, round(gt_bbox_0_1000[3] / 1000.0 * h)))

    arr = np.asarray(rgb, dtype=np.float32)
    blurred = np.asarray(
        rgb.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32
    ) * float(bg_fade)

    # Distance outside the ground-truth rectangle (0 inside the box)
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    dx = np.maximum(0.0, np.maximum(x1 - xs, xs - x2))
    dy = np.maximum(0.0, np.maximum(y1 - ys, ys - y2))

    sigma_x = max(18.0, 0.35 * (x2 - x1))
    sigma_y = max(18.0, 0.35 * (y2 - y1))
    mask = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    mask = mask[:, :, None]  # (H, W, 1)

    blended = np.clip(mask * arr + (1.0 - mask) * blurred, 0.0, 255.0).astype(np.uint8)
    out = Image.fromarray(blended, mode="RGB")

    if draw_outline:
        draw = ImageDraw.Draw(out)
        draw.rectangle([x1, y1, x2, y2], outline=(250, 204, 21), width=2)

    return out


def build_privileged_question(
    base_question: str,
    *,
    privileged_hint: str = "",
    has_visual_mask: bool = False,
) -> str:
    """Attach minimal generalizing guidance for the privileged model (no answer copy)."""
    parts = [base_question]
    hints: list[str] = []
    if has_visual_mask:
        hints.append(
            "A soft yellow-outlined highlight marks the target region in this screenshot. "
            "Use it only as visual focus and output the tight [x1, y1, x2, y2] coordinates in the exact requested JSON format."
        )
    if privileged_hint.strip():
        hints.append(f"Guidance: {privileged_hint.strip()}")
    if hints:
        parts.append("\n".join(hints))
    return "\n\n".join(parts)

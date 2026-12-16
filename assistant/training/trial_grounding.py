"""Leak-free synthetic GUI grounding dataset generator & paired LoRA trial evaluator.

Splits strictly by source screen/layout group BEFORE generating hints or masks
so held-out screens never share layout geometry with training screens.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from assistant.experiments.evaluation import (
    center_in_box,
    compute_iou,
    parse_bbox_from_response,
)
from assistant.training.privileged import (
    build_gaussian_soft_mask_image,
    build_privileged_question,
)
from assistant.visual.steps import build_question_messages
from assistant.visual.vlm_client import DEFAULT_INFERENCE_URL, VlmClient


def _render_screen_and_target(
    rng: random.Random,
    *,
    screen_idx: int,
    width: int = 960,
    height: int = 540,
) -> tuple[Image.Image, str, tuple[int, int, int, int]]:
    """Render a realistic social/app layout with multiple cards and one target element."""
    dark = screen_idx % 2 == 0
    bg = (18, 22, 30) if dark else (242, 244, 248)
    card_bg = (30, 36, 48) if dark else (255, 255, 255)
    border = (60, 72, 92) if dark else (200, 208, 220)
    fg = (238, 242, 248) if dark else (24, 28, 36)
    muted = (145, 160, 180) if dark else (100, 112, 128)

    img = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(img)

    # Top header bar + subtle icons
    d.rectangle([0, 0, width, 46], fill=(24, 30, 42) if dark else (230, 234, 242))
    d.text((18, 15), f"FeedApp #{screen_idx}", fill=fg)

    # Left sidebar (distractor)
    sidebar_w = rng.randint(130, 190)
    d.rectangle(
        [0, 46, sidebar_w, height], fill=(22, 27, 36) if dark else (235, 238, 244)
    )
    for i, nav in enumerate(["Home", "Friends", "Groups", "Saved", "Alerts"]):
        ny = 72 + i * 38
        d.rectangle([16, ny, sidebar_w - 16, ny + 26], fill=card_bg, outline=border)
        d.text((26, ny + 7), nav, fill=muted)

    # Right sidebar (distractor)
    right_x = width - rng.randint(150, 210)
    d.rectangle(
        [right_x, 46, width, height], fill=(22, 27, 36) if dark else (235, 238, 244)
    )
    d.text((right_x + 14, 66), "Sponsored", fill=muted)
    d.rectangle([right_x + 14, 92, width - 14, 210], fill=(120, 70, 50), outline=border)

    # Central feed column with 2 varied posts; choose one embedded media box or action button
    col_x1 = sidebar_w + rng.randint(18, 36)
    col_x2 = right_x - rng.randint(18, 36)
    y_cur = 60 + rng.randint(0, 18)

    palettes = [
        (37, 99, 235),
        (15, 118, 110),
        (147, 51, 234),
        (180, 83, 9),
        (190, 18, 60),
    ]
    candidates: list[tuple[str, tuple[int, int, int, int]]] = []

    for p_idx in range(2):
        card_h = rng.randint(185, 215)
        if y_cur + card_h > height - 10:
            break
        d.rectangle(
            [col_x1, y_cur, col_x2, y_cur + card_h],
            fill=card_bg,
            outline=border,
            width=2,
        )
        author = f"User_{screen_idx}_{p_idx}"
        d.text((col_x1 + 14, y_cur + 10), f"{author} · {p_idx + 2}h", fill=muted)
        d.text(
            (col_x1 + 14, y_cur + 30),
            f"Update {screen_idx}-{p_idx}: visual workflow note",
            fill=fg,
        )

        # Embedded media graphic inside post
        mx1 = col_x1 + rng.randint(14, 28)
        mx2 = col_x2 - rng.randint(14, 28)
        my1 = y_cur + 56
        my2 = y_cur + card_h - 38
        col = palettes[(screen_idx + p_idx) % len(palettes)]
        d.rectangle([mx1, my1, mx2, my2], fill=col)
        d.ellipse(
            [mx1 + 24, my1 + 16, mx1 + 88, min(my2 - 8, my1 + 80)], fill=(250, 204, 21)
        )
        d.text(
            (mx1 + 104, (my1 + my2) // 2 - 6),
            f"Media {screen_idx}.{p_idx}",
            fill=(255, 255, 255),
        )

        # Action row: Like | Comment | Save
        btn_y1 = my2 + 7
        btn_y2 = y_cur + card_h - 8
        save_x1 = mx2 - 74
        save_x2 = mx2
        d.rectangle(
            [save_x1, btn_y1, save_x2, btn_y2], fill=(59, 130, 246), outline=border
        )
        d.text((save_x1 + 18, btn_y1 + 5), "Save", fill=(255, 255, 255))

        candidates.append(
            (f"the embedded media graphic inside {author}'s post", (mx1, my1, mx2, my2))
        )
        candidates.append(
            (
                f"the blue 'Save' button at the bottom of {author}'s post",
                (save_x1, btn_y1, save_x2, btn_y2),
            )
        )
        y_cur += card_h + rng.randint(12, 22)

    desc, px_box = candidates[screen_idx % len(candidates)]
    gt_grid = (
        round(px_box[0] / width * 1000),
        round(px_box[1] / height * 1000),
        round(px_box[2] / width * 1000),
        round(px_box[3] / height * 1000),
    )
    prompt = (
        f"Locate {desc}. Return tight bounding box [x1, y1, x2, y2] on 0..1000 grid.\n"
        'Reply JSON: {"bbox": [x1, y1, x2, y2]}'
    )
    return img, prompt, gt_grid


def generate_screen_split_grounding_dataset(
    out_dir: str | Path,
    *,
    num_train: int = 12,
    num_eval: int = 8,
    seed: int = 1337,
) -> tuple[Path, Path]:
    """Generate leak-free train/eval JSONL files split strictly by screen index."""
    root = Path(out_dir)
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    train_path = root / "train.jsonl"
    eval_path = root / "eval.jsonl"

    def _write_split(path: Path, indices: range, split_name: str) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for idx in indices:
                img, prompt, gt_grid = _render_screen_and_target(rng, screen_idx=idx)
                img_file = img_dir / f"{split_name}_{idx:03d}.png"
                img.save(img_file, format="PNG")
                row = {
                    "sample_id": f"{split_name}_{idx:03d}",
                    "screen_group": f"screen_{idx:03d}",
                    "image_path": str(img_file),
                    "prompt": prompt,
                    "gt_bbox_0_1000": list(gt_grid),
                    "privileged_hint": "Return tight coordinates around the exact element boundary without outer card padding.",
                }
                fh.write(json.dumps(row) + "\n")

    _write_split(train_path, range(0, num_train), "train")
    _write_split(eval_path, range(num_train, num_train + num_eval), "eval")
    return train_path, eval_path


async def evaluate_grounding_jsonl(
    dataset_jsonl: str | Path,
    *,
    inference_url: str = DEFAULT_INFERENCE_URL,
    use_privileged_mask: bool = False,
) -> dict[str, Any]:
    """Evaluate currently loaded model (or active LoRA) on a grounding JSONL split."""
    vlm = VlmClient(inference_url)
    rows = [
        json.loads(line)
        for line in Path(dataset_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ious: list[float] = []
    center_hits = 0
    details: list[dict[str, Any]] = []
    for row in rows:
        img = Image.open(row["image_path"]).convert("RGB")
        gt = tuple(int(v) for v in row["gt_bbox_0_1000"])
        q = row["prompt"]
        if use_privileged_mask:
            img = build_gaussian_soft_mask_image(img, gt)
            q = build_privileged_question(
                q,
                privileged_hint=row.get("privileged_hint", ""),
                has_visual_mask=True,
            )
        res = await vlm.generate(
            build_question_messages(q),
            [img],
            generation_params={"max_new_tokens": 64, "temperature": 0.0},
        )
        pred = parse_bbox_from_response(str(res.get("text", "")))
        iou = compute_iou(pred, gt) if pred is not None else 0.0
        hit = center_in_box(pred, gt) if pred is not None else False
        ious.append(round(iou, 4))
        if hit:
            center_hits += 1
        details.append(
            {
                "sample_id": row["sample_id"],
                "gt": list(gt),
                "pred": list(pred) if pred else None,
                "iou": round(iou, 4),
                "center_hit": hit,
                "raw": str(res.get("text", ""))[:120],
            }
        )
    return {
        "count": len(rows),
        "privileged_mask": use_privileged_mask,
        "mean_iou": round(sum(ious) / max(1, len(ious)), 4),
        "iou_at_0_5": round(sum(1 for v in ious if v >= 0.5) / max(1, len(ious)), 4),
        "center_acc": round(center_hits / max(1, len(rows)), 4),
        "details": details,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--generate-dir", help="Generate train/eval grounding dataset here")
    p.add_argument(
        "--eval-jsonl", help="Evaluate JSONL split against live vii-inference"
    )
    p.add_argument("--privileged", action="store_true")
    p.add_argument("--inference-url", default=DEFAULT_INFERENCE_URL)
    args = p.parse_args()
    if args.generate_dir:
        tr, ev = generate_screen_split_grounding_dataset(args.generate_dir)
        print(json.dumps({"train": str(tr), "eval": str(ev)}, indent=2))
    if args.eval_jsonl:
        out = asyncio.run(
            evaluate_grounding_jsonl(
                args.eval_jsonl,
                inference_url=args.inference_url,
                use_privileged_mask=args.privileged,
            )
        )
        print(json.dumps(out, indent=2))

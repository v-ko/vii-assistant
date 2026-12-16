"""Pure-PyTorch bf16 LoRA On-Policy Self-Distillation (OPSD / GUI-SD) trainer.

Terminology follows the project convention:
- **Inference model**: the active LoRA policy conditioned on raw screenshot + prompt.
- **Privileged model**: same model conditioned on visually-enriched privileged
  context (GUI-SD Gaussian soft mask + minimal generalizing hint), evaluated
  under ``torch.no_grad()`` (either ``current_policy`` per GUI-SD or ``frozen_base``).

Key memory & correctness invariants:
1. Exact completion-token alignment across unequal prompt lengths ``L_inf != L_priv``
   using ``logits_to_keep = T_y + 1`` so ``lm_head`` never materializes a
   ``[seq_len, 151936]`` fp32 tensor.
2. Vision encoder remains frozen with pixel gradients off; LoRA is scoped strictly
   to named language-model linear layers; non-reentrant gradient checkpointing
   (``use_reentrant=False``) and ``use_cache=False`` bound activation VRAM on
   16 GB GPUs (RTX 4060 Ti).
3. Entropy-guided exact full-vocabulary Reverse KL prioritizes coordinate digits
   and confident privileged positions without leaking numeric coordinates.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from PIL import Image
from transformers import AutoProcessor

from assistant.inference.lora import (
    DEFAULT_LORA_SCOPE_PREFIXES,
    DEFAULT_LORA_TARGET_MODULES,
    get_adapters_dir,
    inject_lora,
    lora_parameters,
    save_lora_adapter,
    set_lora_enabled,
)
from assistant.inference.model_manager import _clear_model_rope_deltas
from assistant.model_configs import MODEL_SPECS
from assistant.training.privileged import (
    build_gaussian_soft_mask_image,
    build_privileged_question,
)
from assistant.visual.steps import build_question_messages

log = logging.getLogger(__name__)


@dataclass
class SelfDistillSample:
    sample_id: str
    image_path: str
    prompt: str
    gt_bbox_0_1000: tuple[int, int, int, int] | None = None
    privileged_hint: str = ""
    screen_group: str = ""  # for leak-free train/eval splitting


@dataclass
class SelfDistillConfig:
    model_key: str = "gui_owl_1_5_4b"
    adapter_name: str = "opsd_trial_v1"
    lora_r: int = 16
    lora_alpha: float = 32.0
    lr: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 2
    grad_accum_steps: int = 4
    max_completion_tokens: int = 48
    rollout_temperature: float = 0.6
    max_image_width: int = 1024
    entropy_tau: float = 1.0
    digit_token_boost: float = 2.0
    privileged_mode: str = "current_policy"  # "current_policy" (GUI-SD) | "frozen_base"
    max_grad_norm: float = 1.0
    seed: int = 42


def load_samples_jsonl(path: str | Path) -> list[SelfDistillSample]:
    samples: list[SelfDistillSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            bbox = row.get("gt_bbox_0_1000")
            bbox_t = (
                (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4
                else None
            )
            samples.append(
                SelfDistillSample(
                    sample_id=str(row.get("sample_id") or f"s_{idx}"),
                    image_path=str(row["image_path"]),
                    prompt=str(row["prompt"]),
                    gt_bbox_0_1000=bbox_t,
                    privileged_hint=str(row.get("privileged_hint", "")),
                    screen_group=str(row.get("screen_group", "")),
                )
            )
    return samples


def build_digit_token_mask(
    tokenizer: Any, completion_ids: torch.Tensor
) -> torch.Tensor:
    """Return boolean mask [T_y] marking tokens that contain ASCII digits (0-9)."""
    flags: list[bool] = []
    for tid in completion_ids.detach().cpu().tolist():
        piece = tokenizer.decode([int(tid)], skip_special_tokens=False)
        flags.append(any(ch.isdigit() for ch in piece))
    return torch.tensor(flags, dtype=torch.bool, device=completion_ids.device)


def compute_entropy_guided_reverse_kl(
    inf_logits: torch.Tensor,
    priv_logits: torch.Tensor,
    *,
    digit_mask: torch.Tensor | None = None,
    entropy_tau: float = 1.0,
    digit_boost: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact full-vocabulary entropy-guided Reverse KL over completion tokens.

    Args:
        inf_logits: ``[T_y, V]`` student logits predicting completion tokens ``y[0..T_y-1]``.
        priv_logits: ``[T_y, V]`` privileged logits predicting the same tokens ``y[0..T_y-1]``.
        digit_mask: Optional ``[T_y]`` bool mask boosting coordinate-digit positions.
    """
    if inf_logits.shape != priv_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: inf={tuple(inf_logits.shape)} vs priv={tuple(priv_logits.shape)}"
        )
    if inf_logits.ndim != 2 or inf_logits.shape[0] == 0:
        raise ValueError(
            f"Expected non-empty 2D logits [T_y, V], got {tuple(inf_logits.shape)}"
        )

    # Compute in fp32 for numerical stability; T_y is small (<= 64 tokens)
    log_p_inf = F.log_softmax(inf_logits.float(), dim=-1)
    p_inf = log_p_inf.exp()

    with torch.no_grad():
        log_p_priv = F.log_softmax(priv_logits.float(), dim=-1)
        p_priv = log_p_priv.exp()
        # Per-token privileged entropy H_t >= 0
        priv_entropy = -(p_priv * log_p_priv).sum(dim=-1).clamp(min=0.0)
        # Confident privileged positions receive higher weight
        conf_w = torch.exp(-priv_entropy / max(1e-3, float(entropy_tau))).clamp(
            0.25, 2.0
        )
        if digit_mask is not None and digit_mask.shape[0] == conf_w.shape[0]:
            digit_w = torch.where(
                digit_mask.to(conf_w.device),
                torch.full_like(conf_w, float(digit_boost)),
                torch.ones_like(conf_w),
            )
            weights = conf_w * digit_w
        else:
            weights = conf_w
        weights = weights / weights.mean().clamp(min=1e-6)

    # Reverse KL: D_KL(P_inf || P_priv) = sum_v P_inf(v) * (log P_inf(v) - log P_priv(v))
    kl_per_token = (p_inf * (log_p_inf - log_p_priv)).sum(dim=-1).clamp(min=0.0)
    loss = (weights * kl_per_token).mean()

    stats = {
        "loss": float(loss.detach().item()),
        "mean_kl": float(kl_per_token.detach().mean().item()),
        "mean_priv_entropy": float(priv_entropy.detach().mean().item()),
        "num_tokens": int(inf_logits.shape[0]),
    }
    return loss, stats


def append_completion_to_inputs(
    prompt_inputs: dict[str, Any],
    completion_ids: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Append 1D ``completion_ids`` [T_y] cleanly to compiled multimodal prompt inputs.

    Extends ``input_ids``, ``attention_mask``, and ``mm_token_type_ids`` (if present)
    while keeping ``pixel_values`` and ``image_grid_thw`` intact.
    """
    if completion_ids.ndim != 1 or completion_ids.numel() == 0:
        raise ValueError("completion_ids must be a non-empty 1D tensor")

    comp_2d = completion_ids.to(device=device, dtype=torch.long).unsqueeze(0)
    t_y = int(comp_2d.shape[1])

    out: dict[str, Any] = {}
    for k, v in prompt_inputs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device)
        else:
            out[k] = v

    out["input_ids"] = torch.cat([out["input_ids"], comp_2d], dim=1)
    if "attention_mask" in out and isinstance(out["attention_mask"], torch.Tensor):
        ones = torch.ones((1, t_y), dtype=out["attention_mask"].dtype, device=device)
        out["attention_mask"] = torch.cat([out["attention_mask"], ones], dim=1)
    if "mm_token_type_ids" in out and isinstance(
        out["mm_token_type_ids"], torch.Tensor
    ):
        zeros = torch.zeros(
            (1, t_y), dtype=out["mm_token_type_ids"].dtype, device=device
        )
        out["mm_token_type_ids"] = torch.cat([out["mm_token_type_ids"], zeros], dim=1)
    return out


def extract_completion_logits(
    model: Any,
    full_inputs: dict[str, Any],
    *,
    completion_len: int,
) -> torch.Tensor:
    """Run forward with ``logits_to_keep = completion_len + 1`` and return ``[T_y, V]``.

    The input sequence is ``[prompt (L tokens), completion (T_y tokens)]``.
    Keeping the last ``T_y + 1`` positions returns logits for positions
    ``L - 1, L, ..., L + T_y - 1``. Slicing ``[:-1]`` yields the exact ``T_y``
    distributions predicting ``completion[0 .. T_y - 1]``, strictly excluding
    prompt and padding positions regardless of prompt length ``L``.
    """
    allowed = {
        "input_ids",
        "attention_mask",
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "image_position_ids",
        "mm_token_type_ids",
        "token_type_ids",
    }
    kwargs = {k: v for k, v in full_inputs.items() if k in allowed and v is not None}
    _clear_model_rope_deltas(model)
    try:
        out = model(
            **kwargs,
            use_cache=False,
            logits_to_keep=completion_len + 1,
        )
    finally:
        _clear_model_rope_deltas(model)

    logits = out.logits
    # Expected shape: [1, completion_len + 1, V] (or [1, full_len, V] if model ignored logits_to_keep)
    if logits.shape[1] > completion_len + 1:
        logits = logits[:, -(completion_len + 1) :, :]
    return logits[0, :-1, :]  # [T_y, V]


def _compile_single_image_prompt(
    processor: Any,
    image: Image.Image,
    question: str,
    chat_template_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    messages = build_question_messages(question)
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **(chat_template_params or {}),
    )
    return dict(
        processor(text=[text], images=[image], return_tensors="pt", padding=True)
    )


def _resize_cap(img: Image.Image, max_w: int) -> Image.Image:
    if max_w > 0 and img.width > max_w:
        scale = max_w / float(img.width)
        return img.resize(
            (max_w, max(16, round(img.height * scale))), Image.Resampling.LANCZOS
        )
    return img


def run_self_distill_training(
    samples: list[SelfDistillSample],
    config: SelfDistillConfig,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run an end-to-end pure-PyTorch bf16 LoRA OPSD training run on CUDA."""
    if not samples:
        raise ValueError("No training samples provided")
    if config.model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_key: {config.model_key}")

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    spec = MODEL_SPECS[config.model_key]
    model_id = spec["id"]
    model_cls = getattr(transformers, spec["class"])
    ct_params = dict(spec.get("chat_template_params") or {})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    log.info(
        "Loading %s (%s) on %s dtype=%s ...", config.model_key, model_id, device, dtype
    )
    processor = AutoProcessor.from_pretrained(model_id)
    tokenizer = getattr(processor, "tokenizer", None)
    model = model_cls.from_pretrained(model_id, dtype=dtype).to(device)

    # Inject LoRA strictly into language-model decoder layers; vision tower stays frozen
    lora_summary = inject_lora(
        model,
        r=config.lora_r,
        alpha=config.lora_alpha,
        target_modules=DEFAULT_LORA_TARGET_MODULES,
        scope_prefixes=DEFAULT_LORA_SCOPE_PREFIXES,
        freeze_base=True,
    )

    # Enable non-reentrant gradient checkpointing to stay well inside 16 GB VRAM
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if hasattr(model, "config"):
        model.config.use_cache = False

    trainable = lora_parameters(model)
    optimizer = torch.optim.AdamW(
        trainable, lr=config.lr, weight_decay=config.weight_decay
    )

    # Snapshot initial LoRA weights to verify actual weight change on step 1
    initial_b_norm = float(
        sum(p.detach().float().pow(2).sum().item() for p in trainable) ** 0.5
    )

    step_logs: list[dict[str, Any]] = []
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    pending_micro_steps = 0
    opt_steps = 0
    first_step_grad_norm: float | None = None
    first_step_weight_delta: float | None = None

    def _do_optimizer_step() -> float:
        nonlocal opt_steps, first_step_grad_norm, first_step_weight_delta, pending_micro_steps
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
        grad_norm_val = float(grad_norm.item())
        if not math.isfinite(grad_norm_val):
            raise RuntimeError(f"Non-finite gradient norm detected: {grad_norm_val}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        pending_micro_steps = 0
        opt_steps += 1
        if first_step_grad_norm is None:
            first_step_grad_norm = grad_norm_val
            cur_norm = float(
                sum(p.detach().float().pow(2).sum().item() for p in trainable) ** 0.5
            )
            first_step_weight_delta = abs(cur_norm - initial_b_norm)
        return grad_norm_val

    try:
        for epoch in range(config.epochs):
            for s_idx, sample in enumerate(samples):
                t_step = time.perf_counter()
                raw_img = _resize_cap(
                    Image.open(sample.image_path).convert("RGB"), config.max_image_width
                )
                if sample.gt_bbox_0_1000 is not None:
                    priv_img = build_gaussian_soft_mask_image(
                        raw_img, sample.gt_bbox_0_1000
                    )
                else:
                    priv_img = raw_img

                priv_q = build_privileged_question(
                    sample.prompt,
                    privileged_hint=sample.privileged_hint,
                    has_visual_mask=(sample.gt_bbox_0_1000 is not None),
                )

                inf_prompt_inputs = _compile_single_image_prompt(
                    processor, raw_img, sample.prompt, ct_params
                )
                priv_prompt_inputs = _compile_single_image_prompt(
                    processor, priv_img, priv_q, ct_params
                )

                # Step 1: On-policy rollout y ~ P_inf(. | x)
                model.eval()
                set_lora_enabled(model, True)
                gen_inputs = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in inf_prompt_inputs.items()
                    if v is not None
                }
                prompt_len = int(gen_inputs["input_ids"].shape[1])
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": config.max_completion_tokens,
                    "use_cache": True,
                }
                if config.rollout_temperature > 0.0:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = config.rollout_temperature
                else:
                    gen_kwargs["do_sample"] = False

                _clear_model_rope_deltas(model)
                with torch.no_grad():
                    seq = model.generate(**gen_inputs, **gen_kwargs)
                _clear_model_rope_deltas(model)

                completion_ids = seq[0, prompt_len:].detach()
                if completion_ids.numel() == 0:
                    log.warning(
                        "Empty completion on sample %s; skipping", sample.sample_id
                    )
                    continue
                comp_len = int(completion_ids.numel())

                # Step 2: Privileged forward pass FIRST under no_grad (bound live VRAM)
                if config.privileged_mode == "frozen_base":
                    set_lora_enabled(model, False)
                else:
                    set_lora_enabled(model, True)

                priv_full = append_completion_to_inputs(
                    priv_prompt_inputs, completion_ids, device=device
                )
                with torch.no_grad():
                    priv_logits = extract_completion_logits(
                        model, priv_full, completion_len=comp_len
                    ).detach()
                del priv_full

                # Step 3: Inference forward pass WITH gradients enabled
                model.train()
                set_lora_enabled(model, True)
                inf_full = append_completion_to_inputs(
                    inf_prompt_inputs, completion_ids, device=device
                )
                inf_logits = extract_completion_logits(
                    model, inf_full, completion_len=comp_len
                )
                digit_mask = (
                    build_digit_token_mask(tokenizer, completion_ids)
                    if tokenizer is not None
                    else None
                )
                loss, stats = compute_entropy_guided_reverse_kl(
                    inf_logits,
                    priv_logits,
                    digit_mask=digit_mask,
                    entropy_tau=config.entropy_tau,
                    digit_boost=config.digit_token_boost,
                )

                scaled_loss = loss / float(max(1, config.grad_accum_steps))
                scaled_loss.backward()
                del inf_full, inf_logits, priv_logits, loss, scaled_loss
                micro_step += 1
                pending_micro_steps += 1

                grad_norm_val: float | None = None
                if pending_micro_steps >= config.grad_accum_steps:
                    grad_norm_val = _do_optimizer_step()

                peak_mb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
                    if device.type == "cuda"
                    else 0.0
                )
                rec = {
                    "epoch": epoch,
                    "sample_idx": s_idx,
                    "sample_id": sample.sample_id,
                    "inf_prompt_len": prompt_len,
                    "priv_prompt_len": int(priv_prompt_inputs["input_ids"].shape[1]),
                    **stats,
                    "grad_norm": (
                        round(grad_norm_val, 5) if grad_norm_val is not None else None
                    ),
                    "peak_vram_mb": peak_mb,
                    "elapsed_s": round(time.perf_counter() - t_step, 2),
                }
                step_logs.append(rec)
                log.info(
                    "epoch=%d sample=%d/%d loss=%.4f kl=%.4f H_priv=%.3f grad=%s peak=%.0fMB",
                    epoch,
                    s_idx + 1,
                    len(samples),
                    rec["loss"],
                    rec["mean_kl"],
                    rec["mean_priv_entropy"],
                    rec["grad_norm"],
                    peak_mb,
                )

        # Flush any leftover accumulated gradients even if the final sample produced an empty rollout
        if pending_micro_steps > 0:
            _do_optimizer_step()

        # Save PEFT-compatible adapter
        adapter_dir = (
            Path(output_dir)
            if output_dir is not None
            else get_adapters_dir() / config.adapter_name
        )
        metrics_summary: dict[str, Any] = {
            "config": asdict(config),
            "lora_summary": asdict(lora_summary),
            "num_samples": len(samples),
            "optimizer_steps": opt_steps,
            "first_step_grad_norm": first_step_grad_norm,
            "first_step_weight_delta": first_step_weight_delta,
            "initial_loss": step_logs[0]["loss"] if step_logs else None,
            "final_loss": step_logs[-1]["loss"] if step_logs else None,
            "initial_kl": step_logs[0]["mean_kl"] if step_logs else None,
            "final_kl": step_logs[-1]["mean_kl"] if step_logs else None,
            "peak_vram_mb": max((r["peak_vram_mb"] for r in step_logs), default=0.0),
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "steps": step_logs,
        }
        save_lora_adapter(
            model,
            adapter_dir,
            base_model_key=config.model_key,
            base_model_id=model_id,
            r=config.lora_r,
            alpha=config.lora_alpha,
            target_modules=DEFAULT_LORA_TARGET_MODULES,
            scope_prefixes=DEFAULT_LORA_SCOPE_PREFIXES,
            extra_metadata={
                "method": "opsd_gui_sd",
                "privileged_mode": config.privileged_mode,
                "num_samples": len(samples),
                "optimizer_steps": opt_steps,
            },
        )
        (adapter_dir / "training_metrics.json").write_text(
            json.dumps(metrics_summary, indent=2), encoding="utf-8"
        )
        metrics_summary["adapter_dir"] = str(adapter_dir)
        return metrics_summary
    finally:
        del model, processor, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pure-PyTorch OPSD / GUI-SD LoRA trainer"
    )
    parser.add_argument(
        "--dataset", required=True, help="Path to JSONL training dataset"
    )
    parser.add_argument("--model-key", default="gui_owl_1_5_4b")
    parser.add_argument("--adapter-name", default="opsd_trial_v1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument(
        "--privileged-mode",
        choices=("current_policy", "frozen_base"),
        default="current_policy",
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    samples = load_samples_jsonl(args.dataset)
    cfg = SelfDistillConfig(
        model_key=args.model_key,
        adapter_name=args.adapter_name,
        epochs=args.epochs,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        lora_r=args.rank,
        lora_alpha=float(args.rank * 2),
        max_completion_tokens=args.max_tokens,
        privileged_mode=args.privileged_mode,
    )
    metrics = run_self_distill_training(samples, cfg, output_dir=args.output_dir)
    print(json.dumps({k: v for k, v in metrics.items() if k != "steps"}, indent=2))


if __name__ == "__main__":
    main()

"""Unit tests for GUI-SD Gaussian soft mask and unequal-prompt OPSD token alignment."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from assistant.inference.lora import inject_lora, lora_parameters
from assistant.training.privileged import build_gaussian_soft_mask_image
from assistant.training.self_distill import (
    append_completion_to_inputs,
    compute_entropy_guided_reverse_kl,
    extract_completion_logits,
)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.language_model = nn.Module()
        self.language_model.q_proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask=None,
        use_cache=False,
        logits_to_keep: int | None = None,
        **kwargs,
    ):
        h = torch.tanh(self.language_model.q_proj(self.embed(input_ids)))
        if logits_to_keep is not None:
            h = h[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=self.lm_head(h))


def test_gaussian_soft_mask_preserves_target_and_fades_background() -> None:
    img = Image.new("RGB", (400, 300), (200, 180, 160))
    masked = build_gaussian_soft_mask_image(
        img, (250, 250, 500, 500), draw_outline=False
    )
    arr = np.asarray(masked, dtype=np.float32)
    # Center of target box (x=150, y=112) remains bright; far corner (x=10, y=10) fades strongly
    center_brightness = float(arr[112, 150].mean())
    corner_brightness = float(arr[10, 10].mean())
    assert center_brightness > 170.0
    assert corner_brightness < 75.0


def test_unequal_prompt_completion_alignment_and_opsd_step() -> None:
    torch.manual_seed(7)
    model = _ToyCausalLM(vocab=32, hidden=16)
    inject_lora(
        model,
        r=4,
        alpha=8.0,
        target_modules=("q_proj",),
        scope_prefixes=("language_model",),
    )

    # Deliberately unequal prompt lengths: student L=5, privileged L=11, shared completion T_y=4
    completion = torch.tensor([10, 11, 12, 13], dtype=torch.long)
    inf_prompt = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long),
        "attention_mask": torch.ones((1, 5), dtype=torch.long),
        "mm_token_type_ids": torch.zeros((1, 5), dtype=torch.long),
    }
    priv_prompt = {
        "input_ids": torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15]], dtype=torch.long
        ),
        "attention_mask": torch.ones((1, 11), dtype=torch.long),
        "mm_token_type_ids": torch.zeros((1, 11), dtype=torch.long),
    }

    inf_full = append_completion_to_inputs(
        inf_prompt, completion, device=torch.device("cpu")
    )
    priv_full = append_completion_to_inputs(
        priv_prompt, completion, device=torch.device("cpu")
    )
    assert inf_full["input_ids"].shape == (1, 9)
    assert priv_full["input_ids"].shape == (1, 15)
    assert inf_full["mm_token_type_ids"].shape == (1, 9)

    # Verify extract_completion_logits matches exact full-forward positions L - 1 + t
    full_inf_logits = model(input_ids=inf_full["input_ids"]).logits[0]
    sliced_inf = extract_completion_logits(model, inf_full, completion_len=4)
    assert torch.allclose(sliced_inf, full_inf_logits[4:8], atol=1e-6)

    full_priv_logits = model(input_ids=priv_full["input_ids"]).logits[0]
    sliced_priv = extract_completion_logits(model, priv_full, completion_len=4)
    assert torch.allclose(sliced_priv, full_priv_logits[10:14], atol=1e-6)

    # Verify OPSD reverse KL backprop produces finite nonzero LoRA grads and updates weights
    opt = torch.optim.AdamW(lora_parameters(model), lr=5e-2)
    digit_mask = torch.tensor([False, True, True, False])
    loss0, stats0 = compute_entropy_guided_reverse_kl(
        sliced_inf, sliced_priv.detach(), digit_mask=digit_mask
    )
    assert stats0["mean_kl"] > 0.0
    loss0.backward()
    grads = [p.grad for p in lora_parameters(model)]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads if g is not None)
    before_params = [p.detach().clone() for p in lora_parameters(model)]
    opt.step()
    assert any(
        not torch.allclose(b, a.detach())
        for b, a in zip(before_params, lora_parameters(model), strict=True)
    )

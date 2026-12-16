"""Lightweight pure-PyTorch LoRA adapter utilities (PEFT-compatible format).

Requires only ``torch`` and ``safetensors`` (no ``peft`` or ``bitsandbytes``).
Saves and loads standard ``adapter_config.json`` + ``adapter_model.safetensors``
files under ``~/.cache/vii-assistant/adapters/<name>/`` (overridable via
``VII_ADAPTERS_DIR``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

log = logging.getLogger(__name__)

DEFAULT_ADAPTERS_DIR = Path.home() / ".cache" / "vii-assistant" / "adapters"

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Restrict injection to language-model decoder layers by default so the vision
# encoder and lm_head remain untouched and frozen.
DEFAULT_LORA_SCOPE_PREFIXES: tuple[str, ...] = (
    "model.language_model",
    "language_model",
    "model.layers",
)


class LoRALinear(nn.Module):
    """Drop-in low-rank adapter wrapping a frozen ``nn.Linear`` module."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.enabled = True

        # Freeze base layer parameters
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        device = base_layer.weight.device
        # Keep LoRA adapter parameters in fp32 so small AdamW updates (e.g. lr=2e-5)
        # are never rounded away in bf16; forward() casts activations cleanly.
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty((self.r, self.in_features), device=device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.r), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.enabled:
            return out
        x_in = self.lora_dropout(x)
        if x_in.dtype != self.lora_A.dtype:
            x_in = x_in.to(self.lora_A.dtype)
        delta = torch.nn.functional.linear(
            torch.nn.functional.linear(x_in, self.lora_A),
            self.lora_B,
        )
        if delta.dtype != out.dtype:
            delta = delta.to(out.dtype)
        return out + delta * self.scaling


@dataclass
class LoRAAdapterSummary:
    r: int
    alpha: float
    dropout: float
    target_modules: tuple[str, ...]
    scope_prefixes: tuple[str, ...]
    wrapped_modules: int
    trainable_params: int
    total_params: int


def get_adapters_dir(adapters_dir: str | Path | None = None) -> Path:
    if adapters_dir is not None:
        return Path(adapters_dir)
    env_dir = os.environ.get("VII_ADAPTERS_DIR")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_ADAPTERS_DIR


def _matches_scope(module_name: str, scope_prefixes: tuple[str, ...]) -> bool:
    if not scope_prefixes:
        return True
    return any(
        module_name == p or module_name.startswith(f"{p}.") for p in scope_prefixes
    )


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def remove_lora(model: nn.Module) -> int:
    """Unwrap all ``LoRALinear`` layers back to their underlying ``nn.Linear``."""
    to_unwrap: list[tuple[str, LoRALinear]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, LoRALinear)
    ]
    for name, lora_mod in to_unwrap:
        _set_submodule(model, name, lora_mod.base_layer)
    return len(to_unwrap)


def inject_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES,
    scope_prefixes: tuple[str, ...] = DEFAULT_LORA_SCOPE_PREFIXES,
    freeze_base: bool = True,
) -> LoRAAdapterSummary:
    """Wrap matching ``nn.Linear`` modules with ``LoRALinear``.

    Unwraps any existing LoRA layers first so repeated injection never nests.
    If ``scope_prefixes`` matches zero layers (e.g. tiny test models), callers
    may pass ``scope_prefixes=()`` explicitly.
    """
    remove_lora(model)

    if freeze_base:
        for param in model.parameters():
            param.requires_grad_(False)

    target_set = set(target_modules)
    matches: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_set:
            continue
        if not _matches_scope(name, scope_prefixes):
            continue
        matches.append((name, mod))

    if not matches:
        raise ValueError(
            f"No nn.Linear modules matched target_modules={target_modules} "
            f"under scope_prefixes={scope_prefixes}"
        )

    for name, linear in matches:
        wrapped = LoRALinear(linear, r=r, alpha=alpha, dropout=dropout)
        _set_submodule(model, name, wrapped)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log.info(
        "Injected LoRA (r=%d, alpha=%.1f) into %d layers (trainable=%d / %d params, %.3f%%)",
        r,
        alpha,
        len(matches),
        trainable,
        total,
        100.0 * trainable / max(1, total),
    )
    return LoRAAdapterSummary(
        r=r,
        alpha=alpha,
        dropout=dropout,
        target_modules=tuple(target_modules),
        scope_prefixes=tuple(scope_prefixes),
        wrapped_modules=len(matches),
        trainable_params=trainable,
        total_params=total,
    )


def iter_lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, LoRALinear)
    ]


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, mod in iter_lora_modules(model):
        params.append(mod.lora_A)
        params.append(mod.lora_B)
    return params


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    """Enable or disable all attached ``LoRALinear`` modules in place."""
    mods = iter_lora_modules(model)
    for _, mod in mods:
        mod.enabled = enabled
    return len(mods)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract PEFT-style LoRA weight dict (CPU contiguous tensors)."""
    state: dict[str, torch.Tensor] = {}
    for name, mod in iter_lora_modules(model):
        # PEFT convention: base_model.model.<module>.lora_A.weight
        prefix = f"base_model.model.{name}"
        state[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous()
        state[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous()
    return state


def save_lora_adapter(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    base_model_key: str = "",
    base_model_id: str = "",
    r: int | None = None,
    alpha: float | None = None,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES,
    scope_prefixes: tuple[str, ...] = DEFAULT_LORA_SCOPE_PREFIXES,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save attached LoRA weights in PEFT-compatible directory layout."""
    mods = iter_lora_modules(model)
    if not mods:
        raise RuntimeError("Cannot save LoRA adapter: no LoRALinear modules attached")

    first = mods[0][1]
    eff_r = first.r if r is None else int(r)
    eff_alpha = first.alpha if alpha is None else float(alpha)

    out_dir = Path(adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = out_dir / "adapter_model.safetensors"
    state = lora_state_dict(model)
    save_file(state, str(weights_path))

    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()[:16]
    config: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": eff_r,
        "lora_alpha": eff_alpha,
        "lora_dropout": float(dropout),
        "bias": "none",
        "target_modules": list(target_modules),
        "base_model_name_or_path": base_model_id,
        "vii_base_model_key": base_model_key,
        "vii_scope_prefixes": list(scope_prefixes),
        "vii_wrapped_modules": len(mods),
        "vii_weights_sha256": digest,
    }
    if extra_metadata:
        config["vii_metadata"] = extra_metadata

    (out_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return out_dir


def load_lora_adapter(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    expected_base_model_key: str | None = None,
) -> dict[str, Any]:
    """Attach and load a saved LoRA adapter onto ``model``.

    Validates ``vii_base_model_key`` when provided and cleans up partial
    injections via ``remove_lora`` on any error.
    """
    in_dir = Path(adapter_dir)
    cfg_path = in_dir / "adapter_config.json"
    weights_path = in_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Incomplete LoRA adapter directory {in_dir}: "
            "expected adapter_config.json and adapter_model.safetensors"
        )

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved_base_key = str(config.get("vii_base_model_key", "") or "")
    if (
        expected_base_model_key
        and saved_base_key
        and saved_base_key != expected_base_model_key
    ):
        raise ValueError(
            f"Adapter {in_dir.name!r} targets base model {saved_base_key!r}, "
            f"not currently loaded {expected_base_model_key!r}"
        )

    r = int(config["r"])
    alpha = float(config["lora_alpha"])
    dropout = float(config.get("lora_dropout", 0.0))
    target_modules = tuple(config.get("target_modules", DEFAULT_LORA_TARGET_MODULES))
    scope_prefixes = tuple(
        config.get("vii_scope_prefixes", DEFAULT_LORA_SCOPE_PREFIXES)
    )

    try:
        inject_lora(
            model,
            r=r,
            alpha=alpha,
            dropout=dropout,
            target_modules=target_modules,
            scope_prefixes=scope_prefixes,
            freeze_base=True,
        )

        loaded = load_file(str(weights_path), device="cpu")
        mods = dict(iter_lora_modules(model))
        loaded_count = 0
        for name, mod in mods.items():
            key_a = f"base_model.model.{name}.lora_A.weight"
            key_b = f"base_model.model.{name}.lora_B.weight"
            if key_a not in loaded or key_b not in loaded:
                key_a = f"{name}.lora_A.weight"
                key_b = f"{name}.lora_B.weight"
            if key_a not in loaded or key_b not in loaded:
                raise KeyError(
                    f"Missing LoRA weights for module {name!r} in {weights_path}"
                )
            with torch.no_grad():
                mod.lora_A.copy_(
                    loaded[key_a].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype)
                )
                mod.lora_B.copy_(
                    loaded[key_b].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype)
                )
            loaded_count += 1
    except Exception:
        remove_lora(model)
        raise

    digest = (
        config.get("vii_weights_sha256")
        or hashlib.sha256(weights_path.read_bytes()).hexdigest()[:16]
    )
    return {
        "name": in_dir.name,
        "path": str(in_dir),
        "revision": f"{in_dir.name}:{digest}",
        "r": r,
        "alpha": alpha,
        "wrapped_modules": loaded_count,
        "base_model_key": saved_base_key,
        "metadata": config.get("vii_metadata", {}),
    }


def list_saved_adapters(adapters_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """List valid saved LoRA adapters in ``adapters_dir``."""
    root = get_adapters_dir(adapters_dir)
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        cfg_path = child / "adapter_config.json"
        weights_path = child / "adapter_model.safetensors"
        if not cfg_path.is_file() or not weights_path.is_file():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        entries.append(
            {
                "name": child.name,
                "path": str(child),
                "r": cfg.get("r"),
                "alpha": cfg.get("lora_alpha"),
                "base_model_key": cfg.get("vii_base_model_key", ""),
                "revision": f"{child.name}:{cfg.get('vii_weights_sha256', '')}",
                "size_bytes": weights_path.stat().st_size,
                "metadata": cfg.get("vii_metadata", {}),
            }
        )
    return entries

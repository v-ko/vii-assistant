"""Byte-capped CPU-offloaded KV prefix checkpoint store for Qwen3-VL models.

Design invariants (from Codex Astra review):
1. Captures M-RoPE positional state (``rope_deltas``) alongside ``DynamicCache``
   tensors so interleaved requests (A -> B -> A) never inherit another image's
   positional offsets.
2. Stores cloned K/V tensors on CPU RAM under an explicit byte cap (LRU
   eviction) so 16 GB GPU VRAM is never exhausted by saved checkpoints.
3. Materializes a fresh ``DynamicCache`` cloned onto the target device on every
   hit so ``model.generate()`` never mutates a stored snapshot.
4. Validates exact ``(model_key, adapter_revision, image_hashes, image_grid_thw,
   prefix_input_ids)`` match and requires ``len(full_input_ids) > prefix_len``
   so at least one suffix token runs cleanly through the model head.
5. Explicitly restricts caching to verified ``Qwen3VLForConditionalGeneration``
   architectures; hybrid recurrent models (e.g. Qwen3.5) bypass safely.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from transformers.cache_utils import DynamicCache

log = logging.getLogger(__name__)

# Architectures verified to use pure DynamicCache + M-RoPE rope_deltas.
KV_CACHE_SUPPORTED_CLASSES: frozenset[str] = frozenset(
    {"Qwen3VLForConditionalGeneration"}
)

DEFAULT_MAX_CACHE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB in CPU RAM
DEFAULT_MAX_ENTRIES = 8


def hash_pil_image(img: Image.Image) -> str:
    """Fast deterministic digest of a PIL image's dimensions, mode, and pixels."""
    h = hashlib.sha256()
    h.update(f"{img.mode}:{img.width}x{img.height}:".encode("ascii"))
    h.update(img.tobytes())
    return h.hexdigest()[:24]


def grid_thw_to_tuple(
    image_grid_thw: torch.Tensor | None,
) -> tuple[tuple[int, ...], ...] | None:
    if image_grid_thw is None:
        return None
    return tuple(
        tuple(int(v) for v in row) for row in image_grid_thw.detach().cpu().tolist()
    )


def extract_dynamic_cache_layers_cpu(
    cache: DynamicCache,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    """Copy a DynamicCache's K/V tensors onto contiguous CPU tensors.

    Returns ``(layers, total_bytes)`` where each layer is ``(keys, values)``.
    """
    layers_out: list[tuple[torch.Tensor, torch.Tensor]] = []
    total_bytes = 0

    if hasattr(cache, "layers"):
        for layer in cache.layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is None or values is None:
                continue
            k_cpu = keys.detach().to(device="cpu", copy=True).contiguous()
            v_cpu = values.detach().to(device="cpu", copy=True).contiguous()
            total_bytes += k_cpu.numel() * k_cpu.element_size()
            total_bytes += v_cpu.numel() * v_cpu.element_size()
            layers_out.append((k_cpu, v_cpu))
    elif hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for k, v in zip(cache.key_cache, cache.value_cache, strict=True):
            k_cpu = k.detach().to(device="cpu", copy=True).contiguous()
            v_cpu = v.detach().to(device="cpu", copy=True).contiguous()
            total_bytes += k_cpu.numel() * k_cpu.element_size()
            total_bytes += v_cpu.numel() * v_cpu.element_size()
            layers_out.append((k_cpu, v_cpu))
    else:
        raise TypeError(f"Unsupported cache object type: {type(cache)!r}")

    if not layers_out:
        raise ValueError("DynamicCache has no populated layers")
    return layers_out, total_bytes


def materialize_dynamic_cache(
    layers_cpu: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
) -> DynamicCache:
    """Create a fresh ``DynamicCache`` on ``device`` from CPU layer snapshots."""
    dc = DynamicCache()
    for layer_idx, (k_cpu, v_cpu) in enumerate(layers_cpu):
        dc.update(
            k_cpu.to(device=device, copy=True),
            v_cpu.to(device=device, copy=True),
            layer_idx,
        )
    return dc


@dataclass
class KVCheckpoint:
    checkpoint_id: str
    model_key: str
    adapter_revision: str
    prefix_input_ids: tuple[int, ...]
    image_hashes: tuple[str, ...]
    image_grid_thw: tuple[tuple[int, ...], ...] | None
    rope_deltas_cpu: torch.Tensor | None
    layers_cpu: list[tuple[torch.Tensor, torch.Tensor]]
    byte_size: int
    created_at: float
    last_used_at: float

    @property
    def prefix_len(self) -> int:
        return len(self.prefix_input_ids)

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "model_key": self.model_key,
            "adapter_revision": self.adapter_revision,
            "prefix_len": self.prefix_len,
            "image_count": len(self.image_hashes),
            "byte_size": self.byte_size,
            "has_rope_deltas": self.rope_deltas_cpu is not None,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
        }


class KVCheckpointStore:
    """Thread-safe byte-capped LRU store of CPU-resident KV prefix checkpoints."""

    def __init__(
        self,
        *,
        max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self._max_bytes = max(1, int(max_bytes))
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[str, KVCheckpoint] = OrderedDict()
        self._total_bytes: int = 0
        self._lock = threading.RLock()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def list_metadata(self) -> list[dict[str, Any]]:
        with self._lock:
            return [cp.metadata_dict() for cp in self._entries.values()]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "count": len(self._entries),
                "max_entries": self._max_entries,
                "total_bytes": self._total_bytes,
                "max_bytes": self._max_bytes,
                "checkpoints": [cp.metadata_dict() for cp in self._entries.values()],
            }

    def put(self, checkpoint: KVCheckpoint) -> bool:
        """Insert or replace a checkpoint. Returns False if single entry exceeds max_bytes."""
        with self._lock:
            if checkpoint.byte_size > self._max_bytes:
                log.warning(
                    "KV checkpoint %r (%d bytes) exceeds max_bytes (%d); skipping store",
                    checkpoint.checkpoint_id,
                    checkpoint.byte_size,
                    self._max_bytes,
                )
                return False

            if checkpoint.checkpoint_id in self._entries:
                old = self._entries.pop(checkpoint.checkpoint_id)
                self._total_bytes -= old.byte_size

            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + checkpoint.byte_size > self._max_bytes
            ):
                evicted_id, evicted = self._entries.popitem(last=False)
                self._total_bytes -= evicted.byte_size
                log.info(
                    "Evicted LRU KV checkpoint %r (%d bytes)",
                    evicted_id,
                    evicted.byte_size,
                )

            self._entries[checkpoint.checkpoint_id] = checkpoint
            self._total_bytes += checkpoint.byte_size
            return True

    def delete(self, checkpoint_id: str) -> bool:
        with self._lock:
            entry = self._entries.pop(checkpoint_id, None)
            if entry is None:
                return False
            self._total_bytes -= entry.byte_size
            return True

    def invalidate_all(self) -> int:
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._total_bytes = 0
            return count

    def match(
        self,
        checkpoint_id: str,
        *,
        model_key: str,
        adapter_revision: str,
        full_input_ids: tuple[int, ...],
        image_hashes: tuple[str, ...],
        image_grid_thw: tuple[tuple[int, ...], ...] | None,
    ) -> tuple[KVCheckpoint | None, str]:
        """Look up a checkpoint and verify strict prefix + metadata equivalence.

        Returns ``(checkpoint, reason)``. On hit, reason is ``"hit"``.
        """
        with self._lock:
            cp = self._entries.get(checkpoint_id)
            if cp is None:
                return None, "not_found"
            if cp.model_key != model_key:
                return None, "model_mismatch"
            if cp.adapter_revision != adapter_revision:
                return None, "adapter_mismatch"
            if cp.image_hashes != image_hashes:
                return None, "image_mismatch"
            if cp.image_grid_thw != image_grid_thw:
                return None, "grid_mismatch"
            if len(full_input_ids) <= cp.prefix_len:
                return None, "prompt_not_longer_than_prefix"
            if full_input_ids[: cp.prefix_len] != cp.prefix_input_ids:
                return None, "prefix_token_mismatch"

            cp.last_used_at = time.time()
            self._entries.move_to_end(checkpoint_id)
            return cp, "hit"

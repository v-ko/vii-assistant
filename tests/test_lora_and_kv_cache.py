"""Compact workflow tests for pure-PyTorch LoRA adapters and KV checkpoint store."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from transformers.cache_utils import DynamicCache

from assistant.inference.kv_cache import (
    KVCheckpoint,
    KVCheckpointStore,
    extract_dynamic_cache_layers_cpu,
    hash_pil_image,
    materialize_dynamic_cache,
)
from assistant.inference.lora import (
    inject_lora,
    list_saved_adapters,
    load_lora_adapter,
    lora_parameters,
    remove_lora,
    save_lora_adapter,
    set_lora_enabled,
)


class _ToyMultimodalModel(nn.Module):
    """Minimal model with a frozen vision tower and a language decoder."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(8, 8))
        self.language_model = nn.Module()
        self.language_model.q_proj = nn.Linear(8, 8)
        self.language_model.v_proj = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.language_model.q_proj(x) + self.language_model.v_proj(x)
        return self.lm_head(h)


def test_lora_inject_train_toggle_save_load_and_remove(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _ToyMultimodalModel()
    x = torch.randn(2, 8)
    base_out = model(x).detach().clone()

    # 1. Inject LoRA scoped strictly to language_model (vision + lm_head remain frozen)
    summary = inject_lora(
        model,
        r=4,
        alpha=8.0,
        target_modules=("q_proj", "v_proj"),
        scope_prefixes=("language_model",),
    )
    assert summary.wrapped_modules == 2
    assert not any(p.requires_grad for p in model.visual.parameters())
    assert not any(p.requires_grad for p in model.lm_head.parameters())
    # Zero-init B guarantees identical output immediately after injection
    assert torch.allclose(model(x), base_out, atol=1e-6)

    # 2. One optimizer step produces finite nonzero LoRA grads and changes output
    opt = torch.optim.AdamW(lora_parameters(model), lr=1e-1)
    loss = (model(x) - 1.0).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in lora_parameters(model)]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads if g is not None)
    opt.step()

    adapted_out = model(x).detach().clone()
    assert not torch.allclose(adapted_out, base_out, atol=1e-4)

    # 3. Disabling LoRA restores exact base output (used by privileged pass / rollback)
    set_lora_enabled(model, False)
    assert torch.allclose(model(x), base_out, atol=1e-6)
    set_lora_enabled(model, True)
    assert torch.allclose(model(x), adapted_out, atol=1e-6)

    # 4. Save in PEFT format, unwrap to base, reload onto fresh state, verify parity
    adapter_dir = tmp_path / "trial_adapter"
    save_lora_adapter(
        model,
        adapter_dir,
        base_model_key="gui_owl_1_5_4b",
        target_modules=("q_proj", "v_proj"),
        scope_prefixes=("language_model",),
    )
    listed = list_saved_adapters(tmp_path)
    assert len(listed) == 1 and listed[0]["name"] == "trial_adapter"

    assert remove_lora(model) == 2
    assert torch.allclose(model(x), base_out, atol=1e-6)

    info = load_lora_adapter(model, adapter_dir)
    assert info["wrapped_modules"] == 2
    assert torch.allclose(model(x), adapted_out, atol=1e-6)


def test_kv_checkpoint_store_matching_cloning_and_byte_eviction() -> None:
    dc = DynamicCache()
    k0 = torch.randn(1, 2, 5, 4)
    v0 = torch.randn(1, 2, 5, 4)
    dc.update(k0, v0, 0)
    layers_cpu, nbytes = extract_dynamic_cache_layers_cpu(dc)

    img_a = Image.new("RGB", (32, 32), (10, 20, 30))
    img_b = Image.new("RGB", (32, 32), (200, 20, 30))
    hash_a = hash_pil_image(img_a)
    hash_b = hash_pil_image(img_b)
    assert hash_a != hash_b

    store = KVCheckpointStore(max_bytes=nbytes + 16, max_entries=4)
    cp_a = KVCheckpoint(
        checkpoint_id="img_a",
        model_key="gui_owl_1_5_4b",
        adapter_revision="",
        prefix_input_ids=(1, 2, 3, 4, 5),
        image_hashes=(hash_a,),
        image_grid_thw=((1, 4, 4),),
        rope_deltas_cpu=torch.tensor([[-3]]),
        layers_cpu=layers_cpu,
        byte_size=nbytes,
        created_at=1.0,
        last_used_at=1.0,
    )
    assert store.put(cp_a)

    # Exact prefix match succeeds and materializes an independent clone
    hit, reason = store.match(
        "img_a",
        model_key="gui_owl_1_5_4b",
        adapter_revision="",
        full_input_ids=(1, 2, 3, 4, 5, 99),
        image_hashes=(hash_a,),
        image_grid_thw=((1, 4, 4),),
    )
    assert hit is cp_a and reason == "hit"
    mat = materialize_dynamic_cache(hit.layers_cpu, device=torch.device("cpu"))
    mat.update(torch.ones(1, 2, 1, 4), torch.ones(1, 2, 1, 4), 0)
    assert mat.get_seq_length() == 6
    assert hit.layers_cpu[0][0].shape[2] == 5  # stored snapshot untouched

    # Mismatches (adapter, image, grid, prefix tokens, non-longer prompt) must miss
    assert store.match(
        "img_a",
        model_key="gui_owl_1_5_4b",
        adapter_revision="lora:v1",
        full_input_ids=(1, 2, 3, 4, 5, 99),
        image_hashes=(hash_a,),
        image_grid_thw=((1, 4, 4),),
    ) == (None, "adapter_mismatch")
    assert store.match(
        "img_a",
        model_key="gui_owl_1_5_4b",
        adapter_revision="",
        full_input_ids=(1, 2, 3, 4, 5),
        image_hashes=(hash_a,),
        image_grid_thw=((1, 4, 4),),
    ) == (None, "prompt_not_longer_than_prefix")
    assert store.match(
        "img_a",
        model_key="gui_owl_1_5_4b",
        adapter_revision="",
        full_input_ids=(1, 2, 3, 4, 5, 99),
        image_hashes=(hash_b,),
        image_grid_thw=((1, 4, 4),),
    ) == (None, "image_mismatch")

    # Adding a second checkpoint evicts the first under tight byte budget
    cp_b = KVCheckpoint(
        checkpoint_id="img_b",
        model_key="gui_owl_1_5_4b",
        adapter_revision="",
        prefix_input_ids=(1, 2, 3, 4, 5),
        image_hashes=(hash_b,),
        image_grid_thw=((1, 4, 4),),
        rope_deltas_cpu=torch.tensor([[-5]]),
        layers_cpu=layers_cpu,
        byte_size=nbytes,
        created_at=2.0,
        last_used_at=2.0,
    )
    assert store.put(cp_b)
    assert store.total_bytes == nbytes
    assert store.match(
        "img_a",
        model_key="gui_owl_1_5_4b",
        adapter_revision="",
        full_input_ids=(1, 2, 3, 4, 5, 99),
        image_hashes=(hash_a,),
        image_grid_thw=((1, 4, 4),),
    ) == (None, "not_found")


def test_generate_stream_exception_releases_lock_cleanly() -> None:
    """Regression test for P0 #1: a failing model.generate inside generate_stream must not deadlock."""
    import asyncio
    from types import SimpleNamespace

    from assistant.inference.model_manager import ModelManager

    class _FakeTokenizer:
        def decode(self, ids, **kwargs):
            return ""

    class _ExplodingModel:
        def eval(self):
            return self

        def named_modules(self):
            return []

        def generate(self, **kwargs):
            raise RuntimeError("simulated CUDA OOM")

    mgr = ModelManager(device="cpu")
    mgr._model = _ExplodingModel()
    mgr._processor = SimpleNamespace(tokenizer=_FakeTokenizer())
    mgr._model_key = "gui_owl_1_5_4b"
    mgr._state = "loaded"
    mgr._compile_inputs = lambda *a, **kw: (  # type: ignore[method-assign]
        {"input_ids": torch.tensor([[1, 2]])},
        {"input_ids": torch.tensor([[1, 2]])},
    )

    async def _run() -> None:
        chunks = []
        async for ch in mgr.generate_stream(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], [], {}
        ):
            chunks.append(ch)
        assert chunks == []
        await asyncio.wait_for(mgr._gen_lock.acquire(), timeout=1.0)
        mgr._gen_lock.release()

    asyncio.run(asyncio.wait_for(_run(), timeout=5.0))

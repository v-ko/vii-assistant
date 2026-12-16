from __future__ import annotations

import asyncio
import gc
import logging
import re
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import torch
import transformers
from PIL import Image
from transformers import (
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)
from transformers.cache_utils import DynamicCache

from assistant.inference.kv_cache import (
    KV_CACHE_SUPPORTED_CLASSES,
    KVCheckpoint,
    KVCheckpointStore,
    extract_dynamic_cache_layers_cpu,
    grid_thw_to_tuple,
    hash_pil_image,
    materialize_dynamic_cache,
)
from assistant.inference.lora import (
    get_adapters_dir,
    load_lora_adapter,
    remove_lora,
    set_lora_enabled,
)
from assistant.inference.qwen_tokens import compile_qwen_context
from assistant.model_configs import MODEL_SPECS

log = logging.getLogger(__name__)

_SAFE_ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class _CancelEventCriteria(StoppingCriteria):
    """Stops ``model.generate`` promptly on the next token when ``cancel_event`` is set."""

    def __init__(self, cancel_event: threading.Event | None) -> None:
        self._cancel_event = cancel_event

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any
    ) -> bool:
        return bool(self._cancel_event is not None and self._cancel_event.is_set())


def _apply_sampling(
    logits: torch.Tensor,
    *,
    generated_ids: list[int],
    temperature: float,
    top_p: float | None,
    top_k: int | None,
    repetition_penalty: float | None,
) -> int:
    """Select next token ID from 1-D logits tensor."""
    scores = logits.float().clone()

    if repetition_penalty is not None and repetition_penalty != 1.0 and generated_ids:
        unique_ids = torch.tensor(
            sorted(set(generated_ids)), dtype=torch.long, device=scores.device
        )
        selected = scores.index_select(0, unique_ids)
        penalized = torch.where(
            selected < 0, selected * repetition_penalty, selected / repetition_penalty
        )
        scores.index_copy_(0, unique_ids, penalized)

    if temperature <= 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / float(temperature)

    if top_k is not None and 0 < top_k < scores.shape[0]:
        kth = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < kth, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=True)
        probs = torch.softmax(sorted_scores, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, sorted_idx, sorted_scores)

    probs = torch.softmax(scores, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    return int(next_id.item())


def _get_eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for src in (
        getattr(model, "generation_config", None),
        getattr(model, "config", None),
        tokenizer,
    ):
        if src is None:
            continue
        eos = getattr(src, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple, set)):
            for v in eos:
                if isinstance(v, int):
                    ids.add(v)
    return ids


def _clear_model_rope_deltas(model: Any) -> None:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "rope_deltas"):
        inner.rope_deltas = None
    if hasattr(model, "rope_deltas"):
        model.rope_deltas = None


def _read_model_rope_deltas(model: Any) -> torch.Tensor | None:
    inner = getattr(model, "model", None)
    deltas = getattr(inner, "rope_deltas", None) if inner is not None else None
    if deltas is None:
        deltas = getattr(model, "rope_deltas", None)
    return deltas if isinstance(deltas, torch.Tensor) else None


def _set_model_rope_deltas(model: Any, deltas: torch.Tensor | None) -> None:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "rope_deltas"):
        inner.rope_deltas = deltas


class ModelManager:
    def __init__(self, device: str | None = None):
        self._model: Any | None = None
        self._processor: AutoProcessor | None = None
        self._model_key: str | None = None
        self._state: str = "unloaded"  # "unloaded" | "loading" | "loaded"
        self._device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._load_lock = asyncio.Lock()
        # Serializes all GPU forwards, KV checkpoint operations, and adapter/model
        # mutations so concurrent requests never collide on model-global state
        # (such as Qwen3-VL's ``rope_deltas``) or VRAM.
        self._gen_lock = asyncio.Lock()
        self._model_ready = asyncio.Event()
        self._model_ready.set()

        self._adapter_info: dict[str, Any] | None = None
        self._adapter_revision: str = ""
        self._kv_store = KVCheckpointStore()

    @property
    def state(self) -> str:
        return self._state

    @property
    def current_model_key(self) -> str | None:
        return self._model_key

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def adapter_info(self) -> dict[str, Any] | None:
        return dict(self._adapter_info) if self._adapter_info else None

    @property
    def kv_store(self) -> KVCheckpointStore:
        return self._kv_store

    def _select_dtype(self, precision: str | None = None) -> torch.dtype:
        if precision == "bf16":
            return torch.bfloat16
        if precision == "fp16":
            return torch.float16
        if precision == "fp32":
            return torch.float32
        if self._device.type == "cuda":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32

    def _supports_kv_checkpoints(self) -> bool:
        if self._model is None or not self._model_key:
            return False
        spec = MODEL_SPECS.get(self._model_key, {})
        cls_name = spec.get("class") or type(self._model).__name__
        return cls_name in KV_CACHE_SUPPORTED_CLASSES

    async def load_model(self, model_key: str, *, precision: str | None = None) -> None:
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key: {model_key}")

        async with self._load_lock:
            async with self._gen_lock:
                if self._model_key == model_key and self._state == "loaded":
                    log.info("Model %s already loaded", model_key)
                    return

                self._model_ready.clear()
                self._state = "loading"
                log.info("Loading model %s ...", model_key)

                try:
                    self._release_model()

                    spec = MODEL_SPECS[model_key]
                    model_id = spec["id"]
                    model_class = getattr(transformers, spec["class"])
                    dtype = self._select_dtype(precision)

                    processor = await asyncio.to_thread(
                        AutoProcessor.from_pretrained, model_id
                    )
                    model = await asyncio.to_thread(
                        model_class.from_pretrained, model_id, dtype=dtype
                    )
                    _to = getattr(model, "to")
                    await asyncio.to_thread(_to, self._device)

                    self._processor = processor
                    self._model = model
                    self._model_key = model_key
                    self._state = "loaded"
                    log.info(
                        "Model %s loaded successfully (dtype=%s, device=%s)",
                        model_key,
                        dtype,
                        self._device,
                    )
                except Exception:
                    self._state = "unloaded"
                    self._model_key = None
                    self._model = None
                    self._processor = None
                    log.error("Failed to load model %s", model_key, exc_info=True)
                    raise
                finally:
                    self._model_ready.set()

    async def unload_model(self) -> None:
        async with self._load_lock:
            async with self._gen_lock:
                self._model_ready.clear()
                self._release_model()
                self._state = "unloaded"
                self._model_key = None
                log.info("Model unloaded")
                self._model_ready.set()

    def _release_model(self) -> None:
        self._kv_store.invalidate_all()
        self._adapter_info = None
        self._adapter_revision = ""
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    async def load_adapter(self, adapter_name: str) -> dict[str, Any]:
        """Hot-attach a saved LoRA adapter to the currently loaded model.

        Accepts only safe directory names inside ``get_adapters_dir()`` (blocks
        path traversal), verifies ``base_model_key``, and clears stale adapter
        metadata on any load error.
        """
        async with self._gen_lock:
            if self._model is None or self._state != "loaded":
                raise RuntimeError("No PyTorch model loaded for adapter attachment")
            if not _SAFE_ADAPTER_NAME_RE.match(adapter_name) or adapter_name in (
                ".",
                "..",
            ):
                raise ValueError(f"Invalid adapter name: {adapter_name!r}")
            root = get_adapters_dir().resolve()
            candidate = (root / adapter_name).resolve()
            if candidate.parent != root:
                raise ValueError(
                    f"Adapter path escapes adapters directory: {adapter_name!r}"
                )

            self._kv_store.invalidate_all()
            try:
                info = await asyncio.to_thread(
                    load_lora_adapter,
                    self._model,
                    candidate,
                    expected_base_model_key=self._model_key,
                )
            except Exception:
                await asyncio.to_thread(remove_lora, self._model)
                self._adapter_info = None
                self._adapter_revision = ""
                raise

            self._adapter_info = info
            self._adapter_revision = str(info.get("revision", ""))
            log.info("Loaded LoRA adapter %s onto %s", info["name"], self._model_key)
            return dict(info)

    async def unload_adapter(self) -> dict[str, Any]:
        """Detach any active LoRA adapter and restore clean base weights."""
        async with self._gen_lock:
            self._kv_store.invalidate_all()
            removed = 0
            if self._model is not None:
                removed = await asyncio.to_thread(remove_lora, self._model)
            self._adapter_info = None
            self._adapter_revision = ""
            return {"removed_modules": removed}

    async def get_model(self) -> tuple[Any, AutoProcessor]:
        await self._model_ready.wait()
        if self._model is None or self._processor is None:
            raise RuntimeError("No model loaded")
        return self._model, self._processor

    def get_state_dict(self) -> dict[str, Any]:
        return {
            "model_key": self._model_key,
            "state": self._state,
            "adapter": self.adapter_info,
            "kv_checkpoints": len(self._kv_store.list_metadata()),
        }

    def count_tokens(self, text: str) -> int:
        """Token count of text using the loaded tokenizer (0 if unavailable)."""
        if not text or self._processor is None:
            return 0
        tokenizer = getattr(self._processor, "tokenizer", None)
        if tokenizer is None:
            return 0
        return len(tokenizer.encode(text))

    # --- InferenceBackend generate methods ---

    ALLOWED_MODEL_INPUT_KEYS = {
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

    def _compile_inputs(
        self,
        processor: AutoProcessor,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        *,
        add_generation_prompt: bool = True,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from assistant.inference.context import MessageBatch

        compiled = compile_qwen_context(
            None,
            processor,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
            messages_override=MessageBatch(messages=messages, images=images),
        )
        if not compiled.messages:
            return {}, {}
        inputs = {
            k: v.to(self._device) if isinstance(v, torch.Tensor) else v
            for k, v in compiled.processor_inputs.items()
        }
        model_kwargs = {
            k: v
            for k, v in inputs.items()
            if k in self.ALLOWED_MODEL_INPUT_KEYS and v is not None
        }
        return inputs, model_kwargs

    def _run_cold_generate_sync(
        self,
        model: Any,
        processor: AutoProcessor,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        gen_params: dict[str, Any],
        chat_template_kwargs: dict[str, Any] | None,
        return_first_logits_topk: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        inputs, model_kwargs = self._compile_inputs(
            processor,
            messages,
            images,
            add_generation_prompt=True,
            chat_template_kwargs=chat_template_kwargs,
        )
        if not model_kwargs:
            return {"status": "error", "error_message": "No messages in context"}

        params = dict(gen_params)
        temperature = params.get("temperature")
        if temperature is not None:
            if float(temperature) > 0.0:
                params["do_sample"] = True
            else:
                params["do_sample"] = False
                params.pop("temperature", None)

        if return_first_logits_topk > 0:
            params["return_dict_in_generate"] = True
            params["output_scores"] = True

        model.eval()
        _clear_model_rope_deltas(model)
        try:
            with torch.no_grad():
                out = model.generate(**model_kwargs, **params)
        finally:
            _clear_model_rope_deltas(model)

        prompt_len = int(inputs["input_ids"].shape[1])
        first_topk: list[dict[str, Any]] | None = None
        if return_first_logits_topk > 0 and hasattr(out, "sequences"):
            sequences = out.sequences
            if getattr(out, "scores", None):
                s0 = out.scores[0][0].float()
                k = min(return_first_logits_topk, int(s0.shape[0]))
                vals, idxs = torch.topk(s0, k)
                first_topk = [
                    {"token_id": int(i), "logit": float(v)}
                    for i, v in zip(idxs.tolist(), vals.tolist(), strict=True)
                ]
        else:
            sequences = out

        new_tokens = sequences[:, prompt_len:]
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Processor missing tokenizer for decoding")
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[
            0
        ].strip()
        tokens_len = int(new_tokens.shape[1]) if hasattr(new_tokens, "shape") else 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result: dict[str, Any] = {
            "status": "success",
            "text": decoded,
            "tokens": tokens_len,
            "prompt_tokens": prompt_len,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        if first_topk is not None:
            result["first_logits_topk"] = first_topk
        return result

    def _create_checkpoint_sync(
        self,
        model: Any,
        processor: AutoProcessor,
        checkpoint_id: str,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        chat_template_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not self._supports_kv_checkpoints():
            return {
                "status": "unsupported",
                "reason": "unsupported_cache_type",
                "model_key": self._model_key,
            }

        t0 = time.perf_counter()
        inputs, model_kwargs = self._compile_inputs(
            processor,
            messages,
            images,
            add_generation_prompt=False,
            chat_template_kwargs=chat_template_kwargs,
        )
        if not model_kwargs:
            return {"status": "error", "error_message": "Empty prefix messages"}

        prefix_ids = tuple(int(x) for x in inputs["input_ids"][0].tolist())
        image_hashes = tuple(hash_pil_image(img) for img in images)
        grid_tuple = grid_thw_to_tuple(inputs.get("image_grid_thw"))

        model.eval()
        _clear_model_rope_deltas(model)
        try:
            with torch.no_grad():
                out = model(
                    **model_kwargs,
                    use_cache=True,
                    logits_to_keep=1,
                )
            pkv = getattr(out, "past_key_values", None)
            if not isinstance(pkv, DynamicCache):
                return {
                    "status": "unsupported",
                    "reason": f"unexpected_cache_{type(pkv).__name__}",
                }
            rope_deltas = _read_model_rope_deltas(model)
            rope_deltas_cpu = (
                rope_deltas.detach().to(device="cpu", copy=True).contiguous()
                if rope_deltas is not None
                else None
            )
            layers_cpu, byte_size = extract_dynamic_cache_layers_cpu(pkv)
        finally:
            _clear_model_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        now = time.time()
        cp = KVCheckpoint(
            checkpoint_id=checkpoint_id,
            model_key=self._model_key or "",
            adapter_revision=self._adapter_revision,
            prefix_input_ids=prefix_ids,
            image_hashes=image_hashes,
            image_grid_thw=grid_tuple,
            rope_deltas_cpu=rope_deltas_cpu,
            layers_cpu=layers_cpu,
            byte_size=byte_size,
            created_at=now,
            last_used_at=now,
        )
        stored = self._kv_store.put(cp)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "ok" if stored else "skipped",
            "stored": stored,
            "checkpoint": cp.metadata_dict(),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def _run_checkpointed_generate_sync(
        self,
        model: Any,
        processor: AutoProcessor,
        cp: KVCheckpoint,
        full_input_ids: torch.Tensor,
        gen_params: dict[str, Any],
        return_first_logits_topk: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        prefix_len = cp.prefix_len
        full_len = int(full_input_ids.shape[1])
        suffix_ids = full_input_ids[:, prefix_len:]
        suffix_len = int(suffix_ids.shape[1])
        assert suffix_len >= 1

        max_new_tokens = int(gen_params.get("max_new_tokens", 256))
        temperature = float(gen_params.get("temperature", 0.0))
        if gen_params.get("do_sample") is False:
            temperature = 0.0
        top_p = gen_params.get("top_p")
        top_k = gen_params.get("top_k")
        repetition_penalty = gen_params.get("repetition_penalty")

        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("Processor missing tokenizer for decoding")
        eos_ids = _get_eos_token_ids(model, tokenizer)

        model.eval()
        cache = materialize_dynamic_cache(cp.layers_cpu, device=self._device)
        rope_deltas = (
            cp.rope_deltas_cpu.to(device=self._device, copy=True)
            if cp.rope_deltas_cpu is not None
            else None
        )
        _clear_model_rope_deltas(model)
        _set_model_rope_deltas(model, rope_deltas)

        generated: list[int] = []
        first_topk: list[dict[str, Any]] | None = None
        ttft_ms = 0.0

        try:
            with torch.no_grad():
                # Prefill all suffix tokens cleanly using explicit M-RoPE 3D position_ids.
                pos_range = torch.arange(
                    prefix_len, full_len, dtype=torch.long, device=self._device
                )
                pos_3d = pos_range.view(1, 1, -1).expand(3, 1, -1)
                if rope_deltas is not None:
                    pos_3d = pos_3d + rope_deltas
                attn_mask = torch.ones(
                    (1, full_len), dtype=torch.long, device=self._device
                )
                out = model(
                    input_ids=suffix_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_3d,
                    cache_position=pos_range,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_logits = out.logits[0, -1, :]
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                if return_first_logits_topk > 0:
                    s0 = next_logits.float()
                    k = min(return_first_logits_topk, int(s0.shape[0]))
                    vals, idxs = torch.topk(s0, k)
                    first_topk = [
                        {"token_id": int(i), "logit": float(v)}
                        for i, v in zip(idxs.tolist(), vals.tolist(), strict=True)
                    ]

                cur_pos = full_len
                for _ in range(max_new_tokens):
                    next_id = _apply_sampling(
                        next_logits,
                        generated_ids=generated,
                        temperature=temperature,
                        top_p=float(top_p) if top_p is not None else None,
                        top_k=int(top_k) if top_k is not None else None,
                        repetition_penalty=(
                            float(repetition_penalty)
                            if repetition_penalty is not None
                            else None
                        ),
                    )
                    generated.append(next_id)
                    if next_id in eos_ids or len(generated) >= max_new_tokens:
                        break

                    step_ids = torch.tensor(
                        [[next_id]], dtype=torch.long, device=self._device
                    )
                    step_cache_pos = torch.tensor(
                        [cur_pos], dtype=torch.long, device=self._device
                    )
                    step_pos_3d = torch.full(
                        (3, 1, 1), cur_pos, dtype=torch.long, device=self._device
                    )
                    if rope_deltas is not None:
                        step_pos_3d = step_pos_3d + rope_deltas
                    step_mask = torch.ones(
                        (1, cur_pos + 1), dtype=torch.long, device=self._device
                    )
                    out = model(
                        input_ids=step_ids,
                        attention_mask=step_mask,
                        position_ids=step_pos_3d,
                        cache_position=step_cache_pos,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    next_logits = out.logits[0, -1, :]
                    cur_pos += 1
        finally:
            _clear_model_rope_deltas(model)
            del cache

        decoded = tokenizer.decode(generated, skip_special_tokens=True).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result: dict[str, Any] = {
            "status": "success",
            "text": decoded,
            "tokens": len(generated),
            "prompt_tokens": full_len,
            "cached_prefix_tokens": prefix_len,
            "ttft_ms": round(ttft_ms, 2),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        if first_topk is not None:
            result["first_logits_topk"] = first_topk
        return result

    async def create_checkpoint(
        self,
        checkpoint_id: str,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        chat_template_kwargs: dict[str, Any] | None = None,
        use_adapter: bool = False,
    ) -> dict[str, Any]:
        """Prefill and store a reusable KV prefix checkpoint for shared prompt+images."""
        async with self._gen_lock:
            model, processor = await self.get_model()

            def _work() -> dict[str, Any]:
                set_lora_enabled(model, bool(use_adapter))
                saved_rev = self._adapter_revision
                if not use_adapter:
                    # Tag checkpoint with empty adapter revision when base weights were used
                    self._adapter_revision = ""
                try:
                    return self._create_checkpoint_sync(
                        model,
                        processor,
                        checkpoint_id,
                        messages,
                        images,
                        chat_template_kwargs,
                    )
                finally:
                    self._adapter_revision = saved_rev

            return await asyncio.to_thread(_work)

    async def generate_vlm(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        gen_params: dict[str, Any],
        *,
        chat_template_kwargs: dict[str, Any] | None = None,
        checkpoint_id: str | None = None,
        return_first_logits_topk: int = 0,
        use_adapter: bool = False,
    ) -> dict[str, Any]:
        """Thread-offloaded multimodal generation with optional KV prefix checkpoint reuse.

        LoRA adapters are opt-in per request (``use_adapter=True``) so attaching
        an experimental adapter never silently alters regular assistant traffic.
        """
        async with self._gen_lock:
            model, processor = await self.get_model()

            def _work() -> dict[str, Any]:
                set_lora_enabled(model, bool(use_adapter))
                eff_adapter_rev = self._adapter_revision if use_adapter else ""
                cache_hit = False
                cache_reason = "not_requested"
                if checkpoint_id:
                    if not self._supports_kv_checkpoints():
                        cache_reason = "unsupported_cache_type"
                    else:
                        inputs, model_kwargs = self._compile_inputs(
                            processor,
                            messages,
                            images,
                            add_generation_prompt=True,
                            chat_template_kwargs=chat_template_kwargs,
                        )
                        if not model_kwargs:
                            return {
                                "status": "error",
                                "error_message": "No messages in context",
                            }
                        full_ids = tuple(
                            int(x) for x in inputs["input_ids"][0].tolist()
                        )
                        img_hashes = tuple(hash_pil_image(img) for img in images)
                        grid_tuple = grid_thw_to_tuple(inputs.get("image_grid_thw"))
                        cp, cache_reason = self._kv_store.match(
                            checkpoint_id,
                            model_key=self._model_key or "",
                            adapter_revision=eff_adapter_rev,
                            full_input_ids=full_ids,
                            image_hashes=img_hashes,
                            image_grid_thw=grid_tuple,
                        )
                        if cp is not None:
                            cache_hit = True
                            res = self._run_checkpointed_generate_sync(
                                model,
                                processor,
                                cp,
                                inputs["input_ids"],
                                gen_params,
                                return_first_logits_topk=return_first_logits_topk,
                            )
                            res["cache_hit"] = True
                            res["cache_reason"] = "hit"
                            res["checkpoint_id"] = checkpoint_id
                            return res

                res = self._run_cold_generate_sync(
                    model,
                    processor,
                    messages,
                    images,
                    gen_params,
                    chat_template_kwargs,
                    return_first_logits_topk=return_first_logits_topk,
                )
                res["cache_hit"] = cache_hit
                res["cache_reason"] = cache_reason
                if checkpoint_id:
                    res["checkpoint_id"] = checkpoint_id
                return res

            try:
                return await asyncio.to_thread(_work)
            except Exception as exc:  # noqa: BLE001
                log.error("generate_vlm failed: %s", exc, exc_info=True)
                return {"status": "error", "error_message": str(exc)}

    async def generate(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        gen_params: dict[str, Any],
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Non-streaming generation offloaded to a worker thread (base weights)."""
        return await self.generate_vlm(
            messages,
            images,
            gen_params,
            chat_template_kwargs=chat_template_kwargs,
            use_adapter=False,
        )

    async def generate_stream(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        gen_params: dict[str, Any],
        chat_template_kwargs: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AsyncIterator[str]:
        """Streaming generation serialized under ``_gen_lock`` with safe failure/cancel teardown."""
        async with self._gen_lock:
            model, processor = await self.get_model()

            inputs, model_kwargs = await asyncio.to_thread(
                self._compile_inputs,
                processor,
                messages,
                images,
                add_generation_prompt=True,
                chat_template_kwargs=chat_template_kwargs,
            )
            if not model_kwargs:
                return

            params = dict(gen_params)
            temperature = params.get("temperature")
            if temperature is not None:
                if float(temperature) > 0.0:
                    params["do_sample"] = True
                else:
                    params["do_sample"] = False
                    params.pop("temperature", None)

            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is None:
                raise RuntimeError("Processor has no tokenizer for streaming")

            local_cancel = (
                cancel_event if cancel_event is not None else threading.Event()
            )
            existing_criteria = params.get("stopping_criteria")
            if isinstance(existing_criteria, StoppingCriteriaList):
                criteria = StoppingCriteriaList(
                    [*existing_criteria, _CancelEventCriteria(local_cancel)]
                )
            else:
                criteria = StoppingCriteriaList([_CancelEventCriteria(local_cancel)])
            params["stopping_criteria"] = criteria

            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=60.0
            )
            model.eval()
            set_lora_enabled(model, False)

            loop = asyncio.get_running_loop()
            chunk_queue: asyncio.Queue[str | object] = asyncio.Queue()
            sentinel = object()

            def _run_generate() -> None:
                _clear_model_rope_deltas(model)
                try:
                    with torch.no_grad():
                        model.generate(**model_kwargs, **params, streamer=streamer)
                except Exception as e:
                    log.error("Streaming generation thread error: %s", e, exc_info=True)
                finally:
                    # Always unblock _drain_streamer even if model.generate raises (e.g. CUDA OOM)
                    try:
                        streamer.end()
                    except Exception:  # noqa: BLE001
                        pass
                    _clear_model_rope_deltas(model)

            def _drain_streamer() -> None:
                try:
                    for chunk in streamer:
                        loop.call_soon_threadsafe(chunk_queue.put_nowait, chunk)
                except Exception as exc:
                    log.error("Streamer drain error: %s", exc, exc_info=True)
                finally:
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, sentinel)

            thread = threading.Thread(target=_run_generate, daemon=True)
            thread.start()
            drain_thread = threading.Thread(target=_drain_streamer, daemon=True)
            drain_thread.start()

            try:
                while True:
                    chunk = await chunk_queue.get()
                    if chunk is sentinel:
                        break
                    if local_cancel.is_set():
                        break
                    if not chunk:
                        continue
                    yield str(chunk)
            finally:
                # Signal stop so generation exits on next token, then drain cleanly
                local_cancel.set()
                await asyncio.to_thread(thread.join, 10.0)
                if not thread.is_alive():
                    try:
                        streamer.end()
                    except Exception:  # noqa: BLE001
                        pass
                await asyncio.to_thread(drain_thread.join, 5.0)

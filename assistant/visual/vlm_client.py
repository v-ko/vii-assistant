"""Async HTTP client for vii-inference VLM, KV checkpoints, and LoRA adapters."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
from typing import Any

import httpx
from PIL import Image

log = logging.getLogger(__name__)

DEFAULT_INFERENCE_URL = os.environ.get("VII_INFERENCE_URL", "http://172.30.10.145:8008")


def pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def resize_for_vlm(img: Image.Image, max_width: int = 1280) -> Image.Image:
    """Downscale wide images preserving aspect ratio so VLM token count stays fast."""
    if max_width > 0 and img.width > max_width:
        scale = max_width / float(img.width)
        new_h = max(16, round(img.height * scale))
        return img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    return img


class VlmClient:
    """Async client for ``vii-inference`` VLM, checkpoint, and LoRA routes."""

    def __init__(
        self,
        base_url: str = DEFAULT_INFERENCE_URL,
        *,
        timeout_s: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = httpx.Timeout(
            connect=10.0, read=timeout_s, write=30.0, pool=10.0
        )
        self._last_model_key: str | None = None
        self._last_adapter: str | None = None

    async def status(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{self.base_url}/status")
            resp.raise_for_status()
            return resp.json()

    async def load_model(
        self,
        model_key: str,
        *,
        wait: bool = True,
        timeout_s: float = 180.0,
        switch_stall_s: float = 12.0,
        poll_interval_s: float = 1.5,
    ) -> dict[str, Any]:
        # Explicitly unload any different loaded model first (critical for GGUF -> PyTorch switches)
        try:
            cur = (await self.status()).get("model", {})
        except Exception:  # noqa: BLE001
            cur = {}
        if cur.get("state") == "loaded" and cur.get("model_key") == model_key:
            self._last_model_key = model_key
            return cur
        if cur.get("state") == "loaded" and cur.get("model_key") not in (
            None,
            "",
            model_key,
        ):
            log.info(
                "Unloading previous model %r before switching to %r",
                cur.get("model_key"),
                model_key,
            )
            await self.unload_model()

        async def _post_load() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{self.base_url}/model", json={"model_key": model_key}
                )
                resp.raise_for_status()
                return resp.json()

        data = await _post_load()
        if not wait:
            return data

        start = time.monotonic()
        last_post_at = start
        deadline = start + timeout_s
        retried_switch = False

        while time.monotonic() < deadline:
            st = (await self.status()).get("model", {})
            state = st.get("state")
            loaded_key = st.get("model_key")
            if state == "loaded" and loaded_key == model_key:
                self._last_model_key = model_key
                return st
            elapsed_since_post = time.monotonic() - last_post_at
            if state == "loaded" and loaded_key not in (None, "", model_key):
                if elapsed_since_post >= switch_stall_s:
                    if not retried_switch:
                        log.warning(
                            "desk stayed on %r for %.1fs after load request; forcing unload + retry for %r",
                            loaded_key,
                            elapsed_since_post,
                            model_key,
                        )
                        retried_switch = True
                        await self.unload_model()
                        await _post_load()
                        last_post_at = time.monotonic()
                        continue
                    raise RuntimeError(
                        f"desk remained loaded with {loaded_key!r} instead of switching to {model_key!r}"
                    )
            if state == "unloaded" and elapsed_since_post >= max(
                5.0, switch_stall_s / 2.0
            ):
                raise RuntimeError(
                    f"Model {model_key!r} failed to load (state=unloaded)"
                )
            await asyncio.sleep(poll_interval_s)
        raise TimeoutError(f"Timed out waiting for model {model_key!r} to load")

    async def unload_model(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.delete(f"{self.base_url}/model")
            resp.raise_for_status()
            self._last_model_key = None
            self._last_adapter = None
            return resp.json()

    async def list_adapters(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{self.base_url}/adapters")
            resp.raise_for_status()
            return resp.json()

    async def load_adapter(self, adapter: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/adapter/load", json={"adapter": adapter}
            )
            resp.raise_for_status()
            self._last_adapter = adapter
            return resp.json()

    async def unload_adapter(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.delete(f"{self.base_url}/adapter")
            resp.raise_for_status()
            self._last_adapter = None
            return resp.json()

    async def _recover_from_503_if_unloaded(self) -> bool:
        """If ``desk`` unloaded our active model mid-run, reload it once and report recovery."""
        target_model = self._last_model_key
        if not target_model:
            return False
        target_adapter = self._last_adapter
        try:
            st = (await self.status()).get("model", {})
        except Exception:  # noqa: BLE001
            return False
        if st.get("state") != "unloaded":
            return False
        log.warning(
            "desk returned 503 with model unloaded mid-run; reloading %r and retrying once",
            target_model,
        )
        await self.load_model(target_model, wait=True)
        if target_adapter:
            await self.load_adapter(target_adapter)
        return True

    async def create_checkpoint(
        self,
        checkpoint_id: str,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        *,
        chat_template_params: dict[str, Any] | None = None,
        use_adapter: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "checkpoint_id": checkpoint_id,
            "messages": messages,
            "images_b64": [pil_to_b64_png(im) for im in images],
            "use_adapter": use_adapter,
        }
        if chat_template_params:
            payload["chat_template_params"] = chat_template_params
        for attempt in range(2):
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    f"{self.base_url}/vlm/checkpoints", json=payload
                )
                if (
                    resp.status_code == 503
                    and attempt == 0
                    and await self._recover_from_503_if_unloaded()
                ):
                    continue
                resp.raise_for_status()
                return resp.json()
        raise RuntimeError("Unreachable checkpoint retry loop")

    async def delete_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.delete(
                f"{self.base_url}/vlm/checkpoints/{checkpoint_id}"
            )
            resp.raise_for_status()
            return resp.json()

    async def generate(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
        *,
        generation_params: dict[str, Any] | None = None,
        chat_template_params: dict[str, Any] | None = None,
        checkpoint_id: str | None = None,
        return_first_logits_topk: int = 0,
        use_adapter: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": messages,
            "images_b64": [pil_to_b64_png(im) for im in images],
            "generation_params": generation_params
            or {"max_new_tokens": 512, "temperature": 0.0},
            "return_first_logits_topk": return_first_logits_topk,
            "use_adapter": use_adapter,
        }
        if chat_template_params:
            payload["chat_template_params"] = chat_template_params
        if checkpoint_id:
            payload["checkpoint_id"] = checkpoint_id

        for attempt in range(2):
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(f"{self.base_url}/vlm/generate", json=payload)
                if (
                    resp.status_code == 503
                    and attempt == 0
                    and await self._recover_from_503_if_unloaded()
                ):
                    # Any server-side KV checkpoints were cleared by the unload; fall back to fresh prompt
                    payload.pop("checkpoint_id", None)
                    continue
                resp.raise_for_status()
                return resp.json()
        raise RuntimeError("Unreachable generate retry loop")

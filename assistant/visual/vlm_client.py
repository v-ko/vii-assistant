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

    async def status(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{self.base_url}/status")
            resp.raise_for_status()
            return resp.json()

    async def load_model(
        self, model_key: str, *, wait: bool = True, timeout_s: float = 180.0
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/model", json={"model_key": model_key}
            )
            resp.raise_for_status()
            data = resp.json()
        if not wait:
            return data

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = (await self.status()).get("model", {})
            if st.get("state") == "loaded" and st.get("model_key") == model_key:
                return st
            if st.get("state") == "unloaded":
                # Give background task a moment on very first poll
                if time.monotonic() > deadline - timeout_s + 5.0:
                    raise RuntimeError(
                        f"Model {model_key!r} failed to load (state=unloaded)"
                    )
            await asyncio.sleep(1.5)
        raise TimeoutError(f"Timed out waiting for model {model_key!r} to load")

    async def unload_model(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.delete(f"{self.base_url}/model")
            resp.raise_for_status()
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
            return resp.json()

    async def unload_adapter(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.delete(f"{self.base_url}/adapter")
            resp.raise_for_status()
            return resp.json()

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
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self.base_url}/vlm/checkpoints", json=payload)
            resp.raise_for_status()
            return resp.json()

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

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self.base_url}/vlm/generate", json=payload)
            resp.raise_for_status()
            return resp.json()

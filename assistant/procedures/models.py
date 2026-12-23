"""Async procedures for managing downloadable/active ASR models on vii-inference."""

from __future__ import annotations

import asyncio
import logging

from sivkit.libs.procedure import procedure

from assistant.facade import vii
from assistant.projections import (
    project_asr_models,
    project_llama_runtime,
    set_asr_activating_model,
    set_asr_models_error,
    set_llama_runtime_error,
)

log = logging.getLogger(__name__)

_POLL_INTERVAL_S = 1.0
_poll_task: asyncio.Task | None = None


def _asr_vs():
    return vii.app.view_state.settings_modal_VS.asr_models_section_vs


def _llama_runtime_vs():
    return vii.app.view_state.settings_modal_VS.llama_runtime_section_vs


def _current_server_url() -> str:
    return vii.inference_client.base_url


def ensure_asr_models_polling() -> None:
    """Start a single background poll loop while Settings is open or downloads run."""
    global _poll_task
    if _poll_task is not None and not _poll_task.done():
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    _poll_task = loop.create_task(_poll_asr_models_loop())


async def _poll_asr_models_loop() -> None:
    global _poll_task
    try:
        while True:
            modal_vs = vii.app.view_state.settings_modal_VS
            asr_vs = modal_vs.asr_models_section_vs
            rt_vs = modal_vs.llama_runtime_section_vs
            rt_downloading = rt_vs.runtime.get("state") == "downloading"
            should_poll = (
                modal_vs.visible
                or asr_vs.downloading_count > 0
                or bool(asr_vs.activating_model)
                or rt_downloading
            )
            if not should_poll:
                return
            target_url = _current_server_url()
            if not target_url:
                await asyncio.sleep(_POLL_INTERVAL_S)
                continue
            if modal_vs.visible and not vii.inference_client.connected:
                await vii.inference_client.check_status()
                if _current_server_url() != target_url:
                    continue
            try:
                payload = await vii.inference_client.fetch_models(task="asr")
                if _current_server_url() == target_url:
                    # Preserve action error banners across background polls.
                    project_asr_models(payload, asr_vs, clear_error=False)
            except Exception as exc:  # noqa: BLE001
                log.debug("ASR models poll failed: %s", exc)
                if _current_server_url() == target_url:
                    if modal_vs.visible:
                        set_asr_models_error(asr_vs, str(exc))
                    else:
                        # Stop polling in the background if the server goes offline
                        # while the Settings modal is closed.
                        return
            try:
                rt_payload = await vii.inference_client.fetch_runtime("llama-server")
                if _current_server_url() == target_url:
                    project_llama_runtime(rt_payload, rt_vs, clear_error=False)
            except Exception as exc:  # noqa: BLE001
                log.debug("llama-server runtime poll failed: %s", exc)
            await asyncio.sleep(_POLL_INTERVAL_S)
    finally:
        _poll_task = None


@procedure
async def refresh_asr_models(*, check_server_status: bool = False) -> None:
    """Fetch current ASR model catalog/status from vii-inference."""
    asr_vs = _asr_vs()
    target_url = _current_server_url()
    if not target_url:
        if check_server_status:
            await vii.inference_client.check_status()
        return
    if check_server_status:
        await vii.inference_client.check_status()
    if _current_server_url() != target_url:
        return
    try:
        payload = await vii.inference_client.fetch_models(task="asr")
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to fetch ASR models: %s", exc)
        if _current_server_url() == target_url:
            set_asr_models_error(asr_vs, str(exc))
        return
    if _current_server_url() != target_url:
        return
    project_asr_models(payload, asr_vs, clear_error=True)
    if asr_vs.downloading_count > 0:
        ensure_asr_models_polling()


@procedure
async def download_asr_model(model_key: str) -> None:
    """Trigger an asynchronous model download on vii-inference and start polling."""
    asr_vs = _asr_vs()
    target_url = _current_server_url()
    set_asr_models_error(asr_vs, "")
    try:
        await vii.inference_client.download_model(model_key)
        if _current_server_url() != target_url:
            return
        payload = await vii.inference_client.fetch_models(task="asr")
        if _current_server_url() != target_url:
            return
        project_asr_models(payload, asr_vs, clear_error=True)
        ensure_asr_models_polling()
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to start download for %s: %s", model_key, exc)
        if _current_server_url() == target_url:
            set_asr_models_error(asr_vs, str(exc))


@procedure
async def cancel_asr_model_download(model_key: str) -> None:
    """Cancel an in-progress download on vii-inference."""
    asr_vs = _asr_vs()
    target_url = _current_server_url()
    try:
        await vii.inference_client.cancel_model_download(model_key)
        if _current_server_url() != target_url:
            return
        payload = await vii.inference_client.fetch_models(task="asr")
        if _current_server_url() != target_url:
            return
        project_asr_models(payload, asr_vs, clear_error=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to cancel download for %s: %s", model_key, exc)
        if _current_server_url() == target_url:
            set_asr_models_error(asr_vs, str(exc))


@procedure
async def delete_asr_model(model_key: str) -> None:
    """Delete a downloaded ASR model from vii-inference's cache."""
    asr_vs = _asr_vs()
    target_url = _current_server_url()
    set_asr_models_error(asr_vs, "")
    try:
        await vii.inference_client.delete_model(model_key)
        if _current_server_url() != target_url:
            return
        payload = await vii.inference_client.fetch_models(task="asr")
        if _current_server_url() != target_url:
            return
        project_asr_models(payload, asr_vs, clear_error=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to delete model %s: %s", model_key, exc)
        if _current_server_url() == target_url:
            set_asr_models_error(asr_vs, str(exc))


@procedure
async def activate_asr_model(model_key: str | None) -> None:
    """Set and load (or unload when None) the active ASR model on vii-inference."""
    asr_vs = _asr_vs()
    target_url = _current_server_url()
    target_label = model_key or "__unload__"
    set_asr_models_error(asr_vs, "")
    set_asr_activating_model(asr_vs, target_label)
    try:
        resp = await vii.inference_client.set_active_task_model("asr", model_key)
        if _current_server_url() != target_url:
            return
        models_payload = resp.get("models")
        if isinstance(models_payload, dict):
            project_asr_models(models_payload, asr_vs, clear_error=True)
        else:
            payload = await vii.inference_client.fetch_models(task="asr")
            if _current_server_url() != target_url:
                return
            project_asr_models(payload, asr_vs, clear_error=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to activate ASR model %r: %s", model_key, exc)
        if _current_server_url() == target_url:
            set_asr_models_error(asr_vs, str(exc))
    finally:
        if _current_server_url() == target_url:
            set_asr_activating_model(asr_vs, "")


# ── Managed llama-server runtime procedures ──────────────────────────


@procedure
async def refresh_llama_runtime() -> None:
    """Fetch llama-server runtime status from vii-inference."""
    rt_vs = _llama_runtime_vs()
    target_url = _current_server_url()
    if not target_url:
        return
    try:
        payload = await vii.inference_client.fetch_runtime("llama-server")
    except Exception as exc:  # noqa: BLE001
        log.debug("Failed to fetch llama-server runtime status: %s", exc)
        if _current_server_url() == target_url:
            set_llama_runtime_error(rt_vs, str(exc))
        return
    if _current_server_url() != target_url:
        return
    project_llama_runtime(payload, rt_vs, clear_error=True)
    if rt_vs.runtime.get("state") == "downloading":
        ensure_asr_models_polling()


@procedure
async def download_llama_runtime() -> None:
    """Start downloading the managed Windows Vulkan llama-server runtime."""
    rt_vs = _llama_runtime_vs()
    target_url = _current_server_url()
    set_llama_runtime_error(rt_vs, "")
    try:
        payload = await vii.inference_client.download_runtime("llama-server")
        if _current_server_url() != target_url:
            return
        project_llama_runtime(payload, rt_vs, clear_error=True)
        ensure_asr_models_polling()
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to start llama-server download: %s", exc)
        if _current_server_url() == target_url:
            set_llama_runtime_error(rt_vs, str(exc))


@procedure
async def cancel_llama_runtime_download() -> None:
    """Cancel an in-progress llama-server download."""
    rt_vs = _llama_runtime_vs()
    target_url = _current_server_url()
    try:
        payload = await vii.inference_client.cancel_runtime_download("llama-server")
        if _current_server_url() != target_url:
            return
        project_llama_runtime(payload, rt_vs, clear_error=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to cancel llama-server download: %s", exc)
        if _current_server_url() == target_url:
            set_llama_runtime_error(rt_vs, str(exc))


@procedure
async def delete_llama_runtime() -> None:
    """Delete the managed llama-server runtime from disk."""
    rt_vs = _llama_runtime_vs()
    target_url = _current_server_url()
    set_llama_runtime_error(rt_vs, "")
    try:
        payload = await vii.inference_client.delete_runtime("llama-server")
        if _current_server_url() != target_url:
            return
        project_llama_runtime(payload, rt_vs, clear_error=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to delete llama-server runtime: %s", exc)
        if _current_server_url() == target_url:
            set_llama_runtime_error(rt_vs, str(exc))

"""Projectors: map store state → view state.

Includes:
- Screen layout projector (system screens → ScreenInfoVS)
- Config projector (AppConfig → AssistantSettingsViewState)
- Context delta projector (context store changes → context view state)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sivkit.libs.action import action
from sivkit.storage.change import Change
from sivkit.storage.delta import Delta
from sivkit.storage.origin import Origin

from assistant.actions.snippet import hide_snippet_overlays
from assistant.app.screen_info import ScreenInfoData, ScreenInfoVS
from assistant.inference.context import ContextMessage
from assistant.inference.context_store import OP_SEP
from assistant.model.app_config import ViiConfig

if TYPE_CHECKING:
    from assistant.app.view_state import AppViewState
    from assistant.inference.context import ContextManager
    from assistant.inference_client import InferenceServerClient

log = logging.getLogger(__name__)


@action("screen.project_layout", issuer="service")
def project_screen_layout(
    screen_data: list[ScreenInfoData], app_state: AppViewState
) -> None:
    """Update app_state.screens from compiled screen data.

    Diffs against existing list: updates in place where possible,
    adds/removes as needed. Emits screens_changed when done.

    Also cancels stale snippet overlays when screen list changes.
    """
    existing = app_state.screens
    existing_by_name = {s.name: s for s in existing}
    incoming_names = {d.name for d in screen_data}

    new_list: list[ScreenInfoVS] = []
    changed = False

    for data in screen_data:
        if data.name in existing_by_name:
            vs = existing_by_name[data.name]
            if vs.update_from(data):
                changed = True
            new_list.append(vs)
        else:
            # New screen appeared
            vs = ScreenInfoVS(data, parent=app_state)
            new_list.append(vs)
            changed = True

    # Detect removed screens
    if set(existing_by_name.keys()) != incoming_names:
        changed = True

    if not changed and len(new_list) == len(existing):
        return

    app_state.screens = new_list

    # Cancel active snippet overlays (screenshots are stale)
    if app_state.snippet_overlays:
        log.info("Screen layout changed — cancelling active snippet overlays")
        hide_snippet_overlays(app_state)


# ── Config projector ─────────────────────────────────────────────────────────


def project_config(
    cfg: ViiConfig,
    settings_vs,
    transcription_vs,
    phone_vs,
    server_vs=None,
    hotkeys_vs=None,
    *,
    active_server_url: str | None = None,
) -> None:
    """Project AppConfig changes onto view states.

    Called via closure from the config store's on_changes_callback.
    """
    settings_vs._set_selected_model(cfg.selected_model)
    settings_vs._set_max_new_tokens(cfg.max_new_tokens)
    settings_vs._set_capture_screen(cfg.capture_screen)

    # Transcription settings
    transcription_vs.selected_input_device = cfg.transcription.get("input_device", "")
    transcription_vs.max_saved_recordings = cfg.max_saved_recordings

    phone_vs.account = cfg.phone

    if server_vs is not None:
        from assistant.model.app_config import normalize_inference_server_mode

        mode = normalize_inference_server_mode(
            cfg.inference_server_mode, fallback_url=cfg.inference_server_url
        )
        server_vs.inference_server_mode = mode
        server_vs.inference_server_url = cfg.inference_server_url
        server_vs.using_local_server = mode == "local"
        if active_server_url is not None:
            server_vs.active_server_url = active_server_url

    if hotkeys_vs is not None:
        hotkeys_vs.bindings = cfg.hotkeys


# ── Inference status projector ─────────────────────────────────────


@action("inference.project_status", issuer="service")
def project_inference_status(
    client: InferenceServerClient, app_state: AppViewState
) -> None:
    """Project the inference client's live status onto the view state."""
    status_vs = app_state.inference_status_VS
    status_vs.connected = client.connected
    status_vs.model_state = client.model_state
    status_vs.model_key = client.model_key
    status_vs.pytorch_available = client.pytorch_available


@action("models.project_asr_models", issuer="service")
def project_asr_models(payload: dict, asr_vs, *, clear_error: bool = True) -> None:
    """Project /models?task=asr response onto AsrModelsSectionViewState."""
    models = payload.get("models")
    if isinstance(models, list):
        asr_vs.models = [dict(m) for m in models if isinstance(m, dict)]
    active_map = payload.get("active")
    if isinstance(active_map, dict):
        asr_vs.active_model = str(active_map.get("asr") or "")
    asr_vs.downloading_count = int(payload.get("downloading_count") or 0)
    if clear_error:
        asr_vs.error_message = ""


@action("models.reset_asr_models", issuer="service")
def reset_asr_models(asr_vs) -> None:
    """Clear stale ASR model state (e.g. after switching inference server URL)."""
    asr_vs.models = []
    asr_vs.active_model = ""
    asr_vs.activating_model = ""
    asr_vs.downloading_count = 0
    asr_vs.error_message = ""


@action("models.set_asr_activating", issuer="service")
def set_asr_activating_model(asr_vs, model_key: str) -> None:
    asr_vs.activating_model = model_key


@action("models.set_asr_error", issuer="service")
def set_asr_models_error(asr_vs, message: str) -> None:
    asr_vs.error_message = message


@action("models.project_llama_runtime", issuer="service")
def project_llama_runtime(
    payload: dict, runtime_vs, *, clear_error: bool = True
) -> None:
    """Project /runtimes/llama-server response onto LlamaRuntimeSectionViewState."""
    runtime = (
        payload.get("runtime") if isinstance(payload.get("runtime"), dict) else payload
    )
    if isinstance(runtime, dict):
        runtime_vs.runtime = dict(runtime)
    if clear_error:
        runtime_vs.error_message = ""


@action("models.reset_llama_runtime", issuer="service")
def reset_llama_runtime(runtime_vs) -> None:
    """Clear stale llama-server runtime state (e.g. after switching inference server URL)."""
    runtime_vs.runtime = {}
    runtime_vs.error_message = ""


@action("models.set_llama_runtime_error", issuer="service")
def set_llama_runtime_error(runtime_vs, message: str) -> None:
    runtime_vs.error_message = message


# ── Context store → view state projector ─────────────────────────────────────


def project_context_delta_to_view(
    delta: Delta, origin: Origin | None, ctx_mgr: ContextManager, context_vs
) -> None:
    """Project context store changes onto the context view state."""
    for key, change_data in delta.asdict().items():
        if OP_SEP in key:
            entity_id = key.split(OP_SEP, 1)[0]
            entity = ctx_mgr._store.find_one(id=entity_id)
            if entity and isinstance(entity, ContextMessage):
                context_vs.apply_entity(entity)
        else:
            eid, reverse, forward = change_data
            change = Change(eid, reverse, forward)
            if change.is_delete():
                context_vs.remove_entity(eid)
            else:
                entity = ctx_mgr._store.find_one(id=eid)
                if entity and isinstance(entity, ContextMessage):
                    context_vs.apply_entity(entity)

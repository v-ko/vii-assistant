"""FastAPI websocket server exposing context CRUD operations.

Uses sivkit's WebSocketSyncService (authority role) to synchronize the
context store with connected clients.  Streaming text chunks travel as
custom ``text_append`` delta ops inside the standard sync protocol.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import os
import re
import secrets
from contextlib import asynccontextmanager
from typing import Any

# Force verbose backend logs unless explicitly overridden
os.environ.setdefault("LOGLEVEL", "INFO")

import logging

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from sivkit.libs.model import load_from_dict
from sivkit.loop import AsyncioMainLoop, set_main_loop
from sivkit.storage.change import Change
from sivkit.storage.delta import Delta
from sivkit.storage.origin import Origin
from sivkit.storage.websocket_sync_service import WebSocketSyncService

from assistant.inference.authority import authority_guard
from assistant.inference.backend_protocol import InferenceBackend
from assistant.inference.context import ContextManager
from assistant.inference.context_store import ContextStore
from assistant.inference.llama_model_proxy import LlamaModelProxy
from assistant.inference.model_registry import (
    ModelConflictError,
    ModelNotDownloadedError,
    ModelNotFoundError,
    ModelRegistryError,
    ModelRegistryService,
)
from assistant.inference.openai_api import router as openai_router
from assistant.inference.runtime_manager import (
    LLAMA_SERVER_RUNTIME_NAME,
    LlamaRuntimeManager,
    RuntimeConflictError,
    RuntimeUnsupportedError,
)
from assistant.inference.service import InferenceService, generate_oneshot
from assistant.inference.transcription_service import (
    TRANSCRIPTION_MODELS,
    TranscriptionService,
)
from assistant.inference.tts_service import DEFAULT_LANG_CODE, DEFAULT_VOICE, TtsService
from assistant.logging_config import configure_logging
from assistant.model_configs import MODEL_SPECS

log = logging.getLogger(__name__)


def _pytorch_available() -> bool:
    """Return True if optional PyTorch + transformers inference deps are installed."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def _onnxruntime_available() -> bool:
    """Return True if onnxruntime is installed."""
    return importlib.util.find_spec("onnxruntime") is not None


def _is_pytorch_backend(backend: InferenceBackend) -> bool:
    return type(backend).__name__ == "ModelManager"


def _create_pytorch_backend() -> InferenceBackend:
    if not _pytorch_available():
        raise RuntimeError(
            "PyTorch/transformers backend is not installed on this inference server. "
            "Use a GGUF (llama.cpp) model or connect to a remote GPU server."
        )
    from assistant.inference.model_manager import ModelManager

    return ModelManager()


def _backend_for_model(
    model_key: str, *, runtime_manager: LlamaRuntimeManager | None = None
) -> InferenceBackend:
    """Create the appropriate backend instance for a given model key."""
    spec = MODEL_SPECS[model_key]
    if spec.get("backend") == "llama_cpp":
        return LlamaModelProxy(runtime_manager=runtime_manager)
    return _create_pytorch_backend()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    set_main_loop(AsyncioMainLoop())
    app.state.runtime_manager = LlamaRuntimeManager()
    app.state.backend = LlamaModelProxy(runtime_manager=app.state.runtime_manager)
    app.state.model_registry = ModelRegistryService()
    app.state.transcription_service = TranscriptionService(
        registry=app.state.model_registry
    )
    app.state.tts_service = TtsService()
    app.state.active_service = None
    try:
        yield
    finally:
        await app.state.backend.unload_model()


app = FastAPI(lifespan=lifespan)
app.include_router(openai_router)


class LoadModelRequest(BaseModel):
    model_key: str | None = None


class SetActiveTaskModelRequest(BaseModel):
    model_key: str | None = None


@app.get("/status")
async def status() -> dict[str, Any]:
    backend: InferenceBackend = app.state.backend
    transcription_svc: TranscriptionService = app.state.transcription_service
    runtime_mgr: LlamaRuntimeManager = app.state.runtime_manager
    return {
        "status": "ok",
        "service": "inference",
        "model": backend.get_state_dict(),
        "asr": transcription_svc.get_state_dict(),
        "capabilities": {
            "pytorch": _pytorch_available(),
            "llama_cpp": True,
            "onnx_asr": _onnxruntime_available(),
        },
        "runtimes": {
            LLAMA_SERVER_RUNTIME_NAME: runtime_mgr.get_status(),
        },
    }


def _require_llama_runtime_name(runtime_name: str) -> None:
    if runtime_name != LLAMA_SERVER_RUNTIME_NAME:
        raise KeyError(
            f"Unknown runtime: {runtime_name!r} (supported: {LLAMA_SERVER_RUNTIME_NAME!r})"
        )


@app.get("/runtimes/{runtime_name}")
async def get_runtime_status(runtime_name: str) -> Response:
    try:
        _require_llama_runtime_name(runtime_name)
    except KeyError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    runtime_mgr: LlamaRuntimeManager = app.state.runtime_manager
    return JSONResponse({"status": "ok", "runtime": runtime_mgr.get_status()})


@app.post("/runtimes/{runtime_name}/download")
async def start_runtime_download(runtime_name: str) -> Response:
    try:
        _require_llama_runtime_name(runtime_name)
    except KeyError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    runtime_mgr: LlamaRuntimeManager = app.state.runtime_manager
    try:
        entry = runtime_mgr.start_download()
    except RuntimeUnsupportedError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=400
        )
    status_code = 200 if entry.get("state") == "installed" else 202
    return JSONResponse({"status": "ok", "runtime": entry}, status_code=status_code)


@app.delete("/runtimes/{runtime_name}/download")
async def cancel_runtime_download(runtime_name: str) -> Response:
    try:
        _require_llama_runtime_name(runtime_name)
    except KeyError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    runtime_mgr: LlamaRuntimeManager = app.state.runtime_manager
    entry = runtime_mgr.cancel_download()
    return JSONResponse({"status": "ok", "runtime": entry})


@app.delete("/runtimes/{runtime_name}")
async def delete_runtime(runtime_name: str) -> Response:
    try:
        _require_llama_runtime_name(runtime_name)
    except KeyError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    backend: InferenceBackend = app.state.backend
    if isinstance(backend, LlamaModelProxy) and backend.state != "unloaded":
        return JSONResponse(
            {
                "status": "error",
                "error_message": "Cannot delete llama-server while a VLM model is loaded; unload it first.",
            },
            status_code=409,
        )
    runtime_mgr: LlamaRuntimeManager = app.state.runtime_manager
    try:
        entry = runtime_mgr.delete_runtime()
    except RuntimeUnsupportedError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=400
        )
    except RuntimeConflictError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=409
        )
    return JSONResponse({"status": "ok", "runtime": entry})


@app.get("/models")
async def list_managed_models(task: str | None = None) -> dict[str, Any]:
    registry: ModelRegistryService = app.state.model_registry
    transcription_svc: TranscriptionService = app.state.transcription_service
    return registry.list_models(
        task=task,
        runtime_by_model=transcription_svc.get_runtime_states(),
    )


@app.post("/models/{model_key}/download")
async def start_model_download(model_key: str) -> Response:
    registry: ModelRegistryService = app.state.model_registry
    try:
        entry = registry.start_download(model_key)
    except ModelNotFoundError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    status_code = 200 if entry.get("download_state") == "downloaded" else 202
    return JSONResponse({"status": "ok", "model": entry}, status_code=status_code)


@app.delete("/models/{model_key}/download")
async def cancel_model_download(model_key: str) -> Response:
    registry: ModelRegistryService = app.state.model_registry
    try:
        entry = registry.cancel_download(model_key)
    except ModelNotFoundError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    return JSONResponse({"status": "ok", "model": entry})


@app.delete("/models/{model_key}")
async def delete_managed_model(model_key: str, force: bool = False) -> Response:
    registry: ModelRegistryService = app.state.model_registry
    transcription_svc: TranscriptionService = app.state.transcription_service
    try:
        spec = registry.get_spec(model_key)
    except ModelNotFoundError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )

    try:
        if spec.get("task") == "asr":
            entry = await asyncio.to_thread(
                transcription_svc.delete_model, model_key, force=force
            )
        else:
            entry = registry.delete_model(model_key, force=force)
    except ModelConflictError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=409
        )
    return JSONResponse({"status": "ok", "model": entry})


@app.post("/tasks/{task}/active")
async def set_active_task_model(task: str, body: SetActiveTaskModelRequest) -> Response:
    if task != "asr":
        return JSONResponse(
            {
                "status": "error",
                "error_message": f"Unsupported task: {task!r} (supported: 'asr')",
            },
            status_code=400,
        )

    registry: ModelRegistryService = app.state.model_registry
    transcription_svc: TranscriptionService = app.state.transcription_service
    raw_key = (body.model_key or "").strip()
    model_key = None if raw_key in ("", "none") else raw_key

    try:
        asr_state = await asyncio.to_thread(transcription_svc.activate_model, model_key)
    except ModelNotFoundError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    except ModelNotDownloadedError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=409
        )
    except ModelRegistryError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=400
        )
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to activate ASR model %r: %s", model_key, exc, exc_info=True)
        return JSONResponse(
            {
                "status": "error",
                "error_message": str(exc),
                "asr": transcription_svc.get_state_dict(),
            },
            status_code=500,
        )

    return JSONResponse(
        {
            "status": "ok",
            "task": task,
            "asr": asr_state,
            "models": registry.list_models(
                task="asr", runtime_by_model=transcription_svc.get_runtime_states()
            ),
        }
    )


@app.post("/model")
async def load_model(body: LoadModelRequest) -> Response:
    backend: InferenceBackend = app.state.backend
    runtime_mgr: LlamaRuntimeManager = app.state.runtime_manager
    model_key = body.model_key

    if not model_key:
        return JSONResponse(
            {"status": "error", "message": "model_key is required"}, status_code=400
        )

    if model_key not in MODEL_SPECS:
        return JSONResponse(
            {"status": "error", "message": f"Unknown model key: {model_key}"},
            status_code=404,
        )

    # Switch backend type if needed
    spec = MODEL_SPECS[model_key]
    needs_llama = spec.get("backend") == "llama_cpp"
    is_llama = isinstance(backend, LlamaModelProxy)

    if needs_llama:
        if runtime_mgr.resolve_executable() is None:
            return JSONResponse(
                {
                    "status": "error",
                    "error_message": runtime_mgr.missing_executable_message(),
                    "model": backend.get_state_dict(),
                },
                status_code=409,
            )
        if not is_llama:
            await backend.unload_model()
            backend = LlamaModelProxy(runtime_manager=runtime_mgr)
            app.state.backend = backend
    elif is_llama:
        if not _pytorch_available():
            return JSONResponse(
                {
                    "status": "error",
                    "error_message": (
                        "PyTorch/transformers backend is not installed on this inference server. "
                        "Select a GGUF (llama.cpp) model or connect to a remote GPU server."
                    ),
                    "model": backend.get_state_dict(),
                },
                status_code=400,
            )
        await backend.unload_model()
        backend = _create_pytorch_backend()
        app.state.backend = backend

    asyncio.create_task(backend.load_model(model_key))
    return JSONResponse({"status": "accepted", "model": backend.get_state_dict()})


@app.delete("/model")
async def unload_model() -> dict[str, Any]:
    backend: InferenceBackend = app.state.backend
    await backend.unload_model()
    return {"status": "ok", "model": backend.get_state_dict()}


class InferRequest(BaseModel):
    context_data: list[dict[str, Any]]
    generation_params: dict[str, Any] | None = None
    chat_template_params: dict[str, Any] | None = None


class VlmCheckpointRequest(BaseModel):
    checkpoint_id: str
    messages: list[dict[str, Any]]
    images_b64: list[str] = []
    chat_template_params: dict[str, Any] | None = None
    use_adapter: bool = False


class VlmGenerateRequest(BaseModel):
    messages: list[dict[str, Any]]
    images_b64: list[str] = []
    generation_params: dict[str, Any] | None = None
    chat_template_params: dict[str, Any] | None = None
    checkpoint_id: str | None = None
    return_first_logits_topk: int = 0
    use_adapter: bool = False


class LoadAdapterRequest(BaseModel):
    adapter: str


def _decode_b64_images(images_b64: list[str]) -> list[Any]:
    import base64
    import io

    from PIL import Image

    images = []
    for raw_b64 in images_b64:
        if raw_b64.startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        images.append(img)
    return images


@app.post("/vlm/checkpoints")
async def create_vlm_checkpoint(body: VlmCheckpointRequest) -> Response:
    backend: InferenceBackend = app.state.backend
    if backend.state != "loaded":
        return JSONResponse(
            {"status": "error", "error_message": "No model loaded"}, status_code=503
        )
    if not _is_pytorch_backend(backend):
        return JSONResponse(
            {
                "status": "unsupported",
                "reason": "backend_does_not_support_checkpoints",
            },
            status_code=200,
        )
    images = _decode_b64_images(body.images_b64)
    spec = MODEL_SPECS.get(backend.current_model_key or "", {})
    ct_params = {
        **spec.get("chat_template_params", {}),
        **(body.chat_template_params or {}),
    }
    result = await backend.create_checkpoint(
        body.checkpoint_id,
        body.messages,
        images,
        chat_template_kwargs=ct_params or None,
        use_adapter=body.use_adapter,
    )
    return JSONResponse(result)


@app.get("/vlm/checkpoints")
async def list_vlm_checkpoints() -> dict[str, Any]:
    backend: InferenceBackend = app.state.backend
    if _is_pytorch_backend(backend):
        return {"status": "ok", **backend.kv_store.stats()}
    return {"status": "ok", "count": 0, "total_bytes": 0, "checkpoints": []}


@app.delete("/vlm/checkpoints/{checkpoint_id}")
async def delete_vlm_checkpoint(checkpoint_id: str) -> dict[str, Any]:
    backend: InferenceBackend = app.state.backend
    if _is_pytorch_backend(backend):
        deleted = backend.kv_store.delete(checkpoint_id)
        return {"status": "ok", "deleted": deleted}
    return {"status": "ok", "deleted": False}


@app.post("/vlm/generate")
async def vlm_generate(body: VlmGenerateRequest) -> Response:
    """Multimodal generation endpoint with optional KV prefix checkpoint reuse."""
    backend: InferenceBackend = app.state.backend
    if backend.state != "loaded":
        return JSONResponse(
            {"status": "error", "error_message": "No model loaded"}, status_code=503
        )
    images = _decode_b64_images(body.images_b64)
    spec = MODEL_SPECS.get(backend.current_model_key or "", {})
    ct_params = {
        **spec.get("chat_template_params", {}),
        **(body.chat_template_params or {}),
    }
    gen_params = dict(body.generation_params or {})
    gen_params.setdefault("max_new_tokens", 512)

    if _is_pytorch_backend(backend):
        result = await backend.generate_vlm(
            body.messages,
            images,
            gen_params,
            chat_template_kwargs=ct_params or None,
            checkpoint_id=body.checkpoint_id,
            return_first_logits_topk=body.return_first_logits_topk,
            use_adapter=body.use_adapter,
        )
    else:
        result = await backend.generate(
            body.messages,
            images,
            gen_params,
            chat_template_kwargs=ct_params or None,
        )
        result.setdefault("cache_hit", False)
        result.setdefault("cache_reason", "backend_not_pytorch")
    return JSONResponse(result)


@app.get("/adapters")
async def list_adapters() -> dict[str, Any]:
    backend: InferenceBackend = app.state.backend
    if not _pytorch_available():
        return {"status": "ok", "active": None, "adapters": []}
    from assistant.inference.lora import list_saved_adapters

    active = backend.adapter_info if _is_pytorch_backend(backend) else None
    return {
        "status": "ok",
        "active": active,
        "adapters": list_saved_adapters(),
    }


@app.post("/adapter/load")
async def load_adapter(body: LoadAdapterRequest) -> Response:
    backend: InferenceBackend = app.state.backend
    if not _is_pytorch_backend(backend) or backend.state != "loaded":
        return JSONResponse(
            {
                "status": "error",
                "error_message": "A PyTorch model must be loaded before attaching a LoRA adapter",
            },
            status_code=409,
        )
    try:
        info = await backend.load_adapter(body.adapter)
    except FileNotFoundError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=404
        )
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to load adapter %r: %s", body.adapter, exc, exc_info=True)
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=500
        )
    return JSONResponse({"status": "ok", "adapter": info})


@app.delete("/adapter")
async def unload_adapter() -> Response:
    backend: InferenceBackend = app.state.backend
    if not _is_pytorch_backend(backend):
        return JSONResponse({"status": "ok", "removed_modules": 0})
    res = await backend.unload_adapter()
    return JSONResponse({"status": "ok", **res})


@app.post("/infer")
async def infer(body: InferRequest) -> dict[str, Any]:
    """Stateless single-shot inference from serialized context items."""
    backend: InferenceBackend = app.state.backend
    if backend.state != "loaded":
        return {"status": "error", "error_message": "No model loaded"}

    # Hydrate a throwaway ContextManager from the provided entity dicts
    ctx = ContextManager()
    entities = [load_from_dict(d) for d in body.context_data]
    ctx.store.load_data(entities)

    result = await generate_oneshot(
        ctx,
        backend,
        gen_params=body.generation_params,
        chat_template_params=body.chat_template_params,
    )
    return result


@app.get("/context/{focus_mode}")
async def get_raw_context(focus_mode: str) -> dict[str, Any]:
    """Return the structured context for a focus mode.

    The response includes full messages with image metadata.
    The client is responsible for formatting display text.
    """
    service: InferenceService | None = app.state.active_service
    if service is None:
        return {"status": "error", "error_message": "No active session"}

    backend: InferenceBackend = app.state.backend
    if backend.state != "loaded":
        return {"status": "error", "error_message": "Model not loaded"}

    ctx = service.context
    batch = ctx.items_as_qwen_chat_messages(focus_mode=focus_mode)
    if not batch.messages:
        return {
            "status": "ok",
            "prompt": "",
            "messages": [],
            "message_count": 0,
            "image_count": 0,
        }

    # Enrich image placeholders with metadata (dimensions from resolved PIL images)
    enriched_messages = _enrich_image_metadata(batch.messages, batch.images)

    # Apply chat template
    prompt_text: str | None = None
    try:
        if _is_pytorch_backend(backend) and backend._processor is not None:
            from assistant.inference.qwen_tokens import compile_qwen_context

            compiled = compile_qwen_context(
                None, backend._processor, messages_override=batch
            )
            image_token_counts = _get_image_token_counts(
                compiled.processor_inputs, backend._processor
            )
            prompt_text = _replace_image_pads_with_metadata(
                compiled.prompt, batch.images, image_token_counts
            )
    except Exception as exc:
        log.warning("Could not apply chat template: %s", exc)

    return {
        "status": "ok",
        "prompt": prompt_text or "",
        "messages": enriched_messages,
        "message_count": len(batch.messages),
        "image_count": len(batch.images),
    }


def _get_image_token_counts(
    processor_inputs: dict[str, Any], processor: Any
) -> list[int]:
    """Count image_pad tokens per image from the tokenized input_ids."""
    input_ids = processor_inputs.get("input_ids")
    if input_ids is None:
        return []

    tokenizer = processor.tokenizer
    pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")

    ids = input_ids[0].tolist()  # first (only) batch item
    counts: list[int] = []
    i = 0
    while i < len(ids):
        if ids[i] == vision_start_id:
            count = 0
            i += 1
            while i < len(ids) and ids[i] != vision_end_id:
                if ids[i] == pad_id:
                    count += 1
                i += 1
            counts.append(count)
        i += 1
    return counts


def _replace_image_pads_with_metadata(
    prompt: str, images: list[Any], token_counts: list[int]
) -> str:
    """Replace <|vision_start|><|image_pad|><|vision_end|> sequences with image metadata."""
    pattern = r"<\|vision_start\|>((<\|image_pad\|>)+)<\|vision_end\|>"
    img_idx = [0]

    def _replacer(match: re.Match) -> str:
        idx = img_idx[0]
        img_idx[0] += 1
        img = images[idx] if idx < len(images) else None
        tok_count = token_counts[idx] if idx < len(token_counts) else "?"
        if img is not None:
            w, h = img.size
            return f"<|vision_start|>[image {w}x{h}, {tok_count} tokens]<|vision_end|>"
        return match.group(0)

    return re.sub(pattern, _replacer, prompt)


def _enrich_image_metadata(messages: list[dict], images: list[Any]) -> list[dict]:
    """Add width/height to image content entries from resolved PIL images."""
    result = copy.deepcopy(messages)
    img_idx = 0
    for msg in result:
        for part in msg.get("content", []):
            if part.get("type") == "image" and img_idx < len(images):
                w, h = images[img_idx].size
                part["width"] = w
                part["height"] = h
                img_idx += 1
    return result


class TranscribeRequest(BaseModel):
    model_type: str | None = None
    sample_rate: int = 16000
    audio_b64: str  # base64-encoded float32 PCM audio


@app.post("/transcribe")
async def transcribe_audio(body: TranscribeRequest) -> Response:
    """Run chunk-level ASR on base64 float32 PCM audio.

    The audio should be mono, float32 little-endian PCM samples encoded in base64.
    Chunking and stitching are client-side responsibilities.
    """
    import base64

    import numpy as np

    svc: TranscriptionService = app.state.transcription_service

    if body.model_type is not None and body.model_type not in TRANSCRIPTION_MODELS:
        return JSONResponse(
            {
                "status": "error",
                "error_message": f"Unknown model type: {body.model_type}. "
                f"Available: {list(TRANSCRIPTION_MODELS.keys())}",
            },
            status_code=400,
        )

    if body.sample_rate <= 0:
        return JSONResponse(
            {
                "status": "error",
                "error_message": f"Invalid sample_rate: {body.sample_rate} (must be positive)",
            },
            status_code=400,
        )

    try:
        raw = base64.b64decode(body.audio_b64)
    except Exception:
        return JSONResponse(
            {"status": "error", "error_message": "Invalid base64 audio data"},
            status_code=400,
        )

    if len(raw) % 4 != 0:
        return JSONResponse(
            {
                "status": "error",
                "error_message": (
                    f"Invalid float32 PCM byte length ({len(raw)} is not a multiple of 4); "
                    "expected little-endian float32 PCM"
                ),
            },
            status_code=400,
        )

    audio = np.frombuffer(raw, dtype=np.float32)
    if not np.isfinite(audio).all():
        return JSONResponse(
            {
                "status": "error",
                "error_message": (
                    "Audio contains NaN or Inf values; expected little-endian float32 PCM "
                    "(not int16 PCM)"
                ),
            },
            status_code=400,
        )

    try:
        result = await asyncio.to_thread(
            svc.transcribe_chunk,
            audio,
            body.sample_rate,
            body.model_type,
        )
    except Exception as exc:
        log.error("Transcription failed: %s", exc, exc_info=True)
        return JSONResponse({"status": "error", "error_message": str(exc)})

    return JSONResponse(
        {
            "status": "success",
            "text": result.text,
            "words": [
                {"word": w.word, "start": w.start, "end": w.end} for w in result.words
            ],
        }
    )


class TtsRequest(BaseModel):
    text: str
    voice: str = DEFAULT_VOICE
    speed: float = 1.0
    lang_code: str = DEFAULT_LANG_CODE


@app.post("/tts")
async def synthesize_tts(body: TtsRequest) -> Response:
    """Synthesize speech and return base64 int16 PCM + word timings."""
    import base64

    from assistant.inference.tts_service import TtsBusyError

    svc: TtsService = app.state.tts_service
    try:
        result = await svc.synthesize_async(
            body.text,
            voice=body.voice,
            speed=body.speed,
            lang_code=body.lang_code,
        )
    except ValueError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=400
        )
    except TtsBusyError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=503
        )
    except Exception as exc:  # noqa: BLE001
        log.error("TTS synthesis failed: %s", exc, exc_info=True)
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=500
        )

    return JSONResponse(
        {
            "status": "success",
            "audio_pcm16_b64": base64.b64encode(result.pcm16).decode("ascii"),
            "sample_rate": result.sample_rate,
            "duration_ms": result.duration_ms,
            "words": [
                {"word": w.word, "start_ms": w.start_ms, "end_ms": w.end_ms}
                for w in result.words
            ],
        }
    )


@app.post("/tts/stream")
async def synthesize_tts_stream(body: TtsRequest) -> Response:
    """Stream synthesized speech chunks as NDJSON (`application/x-ndjson`)."""
    import base64
    import json

    from assistant.inference.tts_service import TtsBusyError

    svc: TtsService = app.state.tts_service
    try:
        svc.validate_params(
            body.text,
            voice=body.voice,
            speed=body.speed,
            lang_code=body.lang_code,
        )
    except ValueError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=400
        )

    # Start the async generator before returning StreamingResponse so a full
    # synthesis queue fails cleanly with HTTP 503 instead of mid-stream.
    stream_iter = svc.synthesize_stream_async(
        body.text,
        voice=body.voice,
        speed=body.speed,
        lang_code=body.lang_code,
    )
    try:
        first_chunk = await anext(stream_iter, None)
    except ValueError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=400
        )
    except TtsBusyError as exc:
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=503
        )
    except Exception as exc:  # noqa: BLE001
        log.error("TTS stream failed before first chunk: %s", exc, exc_info=True)
        return JSONResponse(
            {"status": "error", "error_message": str(exc)}, status_code=500
        )

    def _chunk_line(chunk: Any) -> bytes:
        payload = {
            "type": "chunk",
            "index": chunk.index,
            "text": chunk.text,
            "audio_pcm16_b64": base64.b64encode(chunk.pcm16).decode("ascii"),
            "sample_rate": chunk.sample_rate,
            "duration_ms": chunk.duration_ms,
            "offset_ms": chunk.offset_ms,
            "words": [
                {"word": w.word, "start_ms": w.start_ms, "end_ms": w.end_ms}
                for w in chunk.words
            ],
        }
        return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")

    async def _ndjson_body():
        total_duration_ms = 0
        sample_rate = 24000
        chunk_count = 0
        try:
            if first_chunk is not None:
                total_duration_ms = first_chunk.offset_ms + first_chunk.duration_ms
                sample_rate = first_chunk.sample_rate
                chunk_count += 1
                yield _chunk_line(first_chunk)
            async for chunk in stream_iter:
                total_duration_ms = chunk.offset_ms + chunk.duration_ms
                sample_rate = chunk.sample_rate
                chunk_count += 1
                yield _chunk_line(chunk)
            done = {
                "type": "done",
                "sample_rate": sample_rate,
                "duration_ms": total_duration_ms,
                "chunk_count": chunk_count,
            }
            yield (json.dumps(done, separators=(",", ":")) + "\n").encode("utf-8")
        except Exception as exc:  # noqa: BLE001
            log.error("TTS stream failed mid-stream: %s", exc, exc_info=True)
            err = {"type": "error", "error_message": str(exc)}
            yield (json.dumps(err, separators=(",", ":")) + "\n").encode("utf-8")
        finally:
            await stream_iter.aclose()

    return StreamingResponse(_ndjson_body(), media_type="application/x-ndjson")


@app.websocket("/ws/context")
async def context_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    backend: InferenceBackend = app.state.backend
    session_id = secrets.token_hex(4)
    log.info("WS accepted session=%s", session_id)

    service = InferenceService(backend, session_id=session_id)
    app.state.active_service = service
    store: ContextStore = service.context._store
    pending_tasks: set[asyncio.Task] = set()

    # --- Wire inference trigger on remote changes ---
    sync = WebSocketSyncService(store, role="authority")

    # Register the write-authority guard FIRST so it fires before any
    # propagation. It raises ValueError if this process (the inference server)
    # writes a field it does not own.
    def _authority_guard(delta: Delta, origin: Origin | None = None) -> None:
        if origin is sync.origin:
            return
        authority_guard("inference-server", delta)

    store.add_on_changes_callback(_authority_guard)

    def _on_remote_changes(delta: Delta, origin: Origin | None = None) -> None:
        if origin is not sync.origin:
            return
        for change in delta.changes():
            # Check for cancellation signals on any change (even updates to dispatched items)
            service.check_cancellation(change)

            # Supervision: a pass/correct verdict on a held turn resumes its
            # withheld continuation.
            resume_item = service.resume_target(change)
            if resume_item is not None:
                rtask = asyncio.create_task(service._resume_held_turn(resume_item))
                pending_tasks.add(rtask)
                rtask.add_done_callback(pending_tasks.discard)
                rtask.add_done_callback(
                    lambda t: (
                        log.error(
                            "WS session=%s resume task exception: %s",
                            session_id,
                            t.exception(),
                        )
                        if not t.cancelled() and t.exception()
                        else None
                    )
                )

            if change.is_delete():
                continue
            if not change.forward_component:
                continue

            async def _safe_handle(c: Change = change) -> None:
                try:
                    await service.handle_change(c)
                except asyncio.CancelledError:
                    log.info("WS session=%s task cancelled", session_id)
                except Exception as exc:  # noqa: BLE001
                    log.error(
                        "WS session=%s inference handle_change failed: %s",
                        session_id,
                        exc,
                        exc_info=True,
                    )

            task = asyncio.create_task(_safe_handle())
            pending_tasks.add(task)
            task.add_done_callback(pending_tasks.discard)
            task.add_done_callback(
                lambda t: (
                    log.error(
                        "WS session=%s task exception: %s",
                        session_id,
                        t.exception(),
                    )
                    if not t.cancelled() and t.exception()
                    else None
                )
            )

    store.add_on_changes_callback(_on_remote_changes)

    # --- Run the sync protocol ---
    async def send(msg: dict) -> None:
        await websocket.send_json(msg)

    async def receive() -> dict:
        try:
            return await websocket.receive_json()
        except WebSocketDisconnect as exc:
            code = getattr(exc, "code", None)
            reason = getattr(exc, "reason", "")
            if code == 1000:
                log.info(
                    "WS session=%s closed normally code=%s reason=%s",
                    session_id,
                    code,
                    reason,
                )
            else:
                log.warning(
                    "WS session=%s disconnected code=%s reason=%s",
                    session_id,
                    code,
                    reason,
                )
            raise asyncio.CancelledError from exc

    try:
        await sync.run(send, receive)
    except asyncio.CancelledError:
        pass
    except Exception as exc:  # noqa: BLE001
        log.error("WS session=%s error: %s", session_id, exc, exc_info=True)
    finally:
        store.remove_on_changes_callback(_on_remote_changes)

        # Signal all active generations to stop
        for event in service._cancel_events.values():
            event.set()

        # Cancel and await all pending inference tasks
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

        if app.state.active_service is service:
            app.state.active_service = None
        log.info("WS session=%s ended", session_id)


def run_server(host: str = "0.0.0.0", port: int = 8008) -> None:
    """Run the inference FastAPI app via uvicorn (safe in frozen bundles)."""
    import uvicorn

    uvicorn.run(app, host=host, port=port)


def main() -> None:
    """CLI entrypoint: run the inference server via uvicorn."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the VII inference server.")
    parser.add_argument(
        "--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8008, help="Bind port (default: 8008)"
    )
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()

# Model classes are stored as plain strings (e.g. "Qwen3VLForConditionalGeneration")
# and resolved by the inference-only model loader.  Importing transformers here
# would pull torch + torchvision into every desktop startup (~4.8 s measured).

# Allowed (width, height) resolutions per model — populated via
# scripts/probe_preprocessor_resolutions.py.  Keep sorted by area ascending.
# These are what the preprocessor actually produces for 16:9-ish inputs.

# Qwen3-VL: dynamic, rounds each edge to nearest multiple of 16.
# All Qwen3-VL-based models share the same scheme.
_QWEN3_VL_RESOLUTIONS: list[tuple[int, int]] = [
    (384, 224),
    (480, 256),
    (640, 352),
    (800, 448),
    (960, 544),
    (1024, 576),
    (1280, 704),
    (1376, 768),
    (1600, 896),
    (1920, 1088),
    (2048, 1152),
    (2560, 1440),
]

# Gemma4: resolution depends on max_soft_tokens (token budget).
# Each budget yields a single fixed resolution for 16:9 inputs.
# patch_size=16, pooling_kernel_size=3, side_mult=48
# Mapping: budget -> (width, height)
_GEMMA4_BUDGET_RESOLUTIONS: dict[int, tuple[int, int]] = {
    70: (528, 288),
    140: (720, 384),
    280: (1056, 576),
    560: (1488, 816),
    1120: (2112, 1200),
}
_GEMMA4_RESOLUTIONS: list[tuple[int, int]] = sorted(
    _GEMMA4_BUDGET_RESOLUTIONS.values(), key=lambda wh: wh[0] * wh[1]
)

MODEL_SPECS = {
    "qwen3_vl_4b": {
        "id": "Qwen/Qwen3-VL-4B-Instruct",
        "class": "Qwen3VLForConditionalGeneration",
        "display_name": "Qwen3-VL 4B",
        "vision": True,
        "allowed_resolutions": _QWEN3_VL_RESOLUTIONS,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
    },
    "qwen3_vl_30b_a3b": {
        "id": "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "class": "Qwen3VLForConditionalGeneration",
        "display_name": "Qwen3-VL 30B (A3B)",
        "vision": True,
        "allowed_resolutions": _QWEN3_VL_RESOLUTIONS,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
    },
    "gui_owl_1_5_4b": {
        "id": "mPLUG/GUI-Owl-1.5-4B-Instruct",
        "class": "Qwen3VLForConditionalGeneration",
        "display_name": "GUI-Owl 1.5 4B",
        "vision": True,
        "allowed_resolutions": _QWEN3_VL_RESOLUTIONS,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
    },
    "qwen3_5_4b": {
        "id": "Qwen/Qwen3.5-4B",
        "class": "Qwen3_5ForConditionalGeneration",
        "display_name": "Qwen3.5 4B",
        "vision": True,
        "allowed_resolutions": _QWEN3_VL_RESOLUTIONS,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
        "chat_template_params": {
            "enable_thinking": False,
        },
    },
    # --- llama.cpp backend models (served via LlamaModelProxy) ---
    # Notes on Gemma 4 vision args:
    #  - --image-max-tokens 1120: highest budget for fine-grained tasks (bbox/OCR).
    #    At 1920x1088 input the server uses ~920 tokens without downscaling.
    #  - --ubatch-size 2048: must be >= image tokens because the SigLIP encoder
    #    uses non-causal attention and requires all image tokens in one ubatch.
    #    Default ubatch (512) crashes with an assertion if image tokens exceed it.
    "gemma4_e4b_gguf": {
        "id": "ggml-org/gemma-4-E4B-it-GGUF",
        "backend": "llama_cpp",
        "display_name": "Gemma 4 E4B (GGUF Q8_0)",
        "vision": True,
        "default_resolution": (1920, 1088),
        "bbox_format": "yxyx",
        "llama_cpp_args": [
            "-hff",
            "gemma-4-E4B-it-Q8_0.gguf",
            "--ctx-size",
            "8192",
            "-ngl",
            "99",
            "--ubatch-size",
            "2048",
            "--image-max-tokens",
            "1120",
            "--parallel",
            "2",
        ],
        "chat_template_params": {
            "enable_thinking": False,
        },
    },
    "gemma4_26b_a4b_gguf": {
        "id": "ggml-org/gemma-4-26B-A4B-it-GGUF",
        "backend": "llama_cpp",
        "display_name": "Gemma 4 26B A4B (GGUF Q4_K_M)",
        "vision": True,
        "default_resolution": (1920, 1088),
        "bbox_format": "yxyx",
        "llama_cpp_args": [
            "-hff",
            "gemma-4-26B-A4B-it-Q4_K_M.gguf",
            "--ctx-size",
            "8192",
            "--ubatch-size",
            "2048",
            "--image-max-tokens",
            "1120",
        ],
        "chat_template_params": {
            "enable_thinking": False,
        },
    },
    "qwen3_6_35b_a3b_gguf": {
        "id": "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF",
        "backend": "llama_cpp",
        "display_name": "Qwen3.6 35B A3B abliterated (GGUF Q4_K)",
        "vision": True,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
        "llama_cpp_args": [
            "-hff",
            "Huihui-Qwen3.6-35B-A3B-abliterated-ggml-model-Q4_K.gguf",
            "--ctx-size",
            "8192",
        ],
        "chat_template_params": {
            "enable_thinking": False,
        },
    },
    "qwen3_6_35b_a3b_gguf_stock": {
        "id": "unsloth/Qwen3.6-35B-A3B-GGUF",
        "backend": "llama_cpp",
        "display_name": "Qwen3.6 35B A3B (GGUF Q4_K_M)",
        "vision": True,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
        "llama_cpp_args": [
            "-hff",
            "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
            "--ctx-size",
            "8192",
        ],
        "chat_template_params": {
            "enable_thinking": False,
        },
    },
    "qwen4_35b_a3b_gguf": {
        "id": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
        "backend": "llama_cpp",
        "display_name": "Qwen4 35B A3B (GGUF UD-IQ4_XS, 200k)",
        "vision": True,
        "default_resolution": (1920, 1088),
        "bbox_format": "xyxy",
        "llama_cpp_args": [
            "--ctx-size",
            "204800",
            "--parallel",
            "1",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "-ot",
            "per_layer_token_embd=CPU",
            "--cpu-moe",
            "--moe-cache-mib",
            "3584",
            "--moe-cache-cpu-share",
            "0.95",
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "2",
            "--reasoning",
            "on",
            "--jinja",
        ],
        "chat_template_params": {
            "enable_thinking": False,
        },
    },
}

DEFAULT_MODEL_KEY = "qwen3_vl_4b"

AVAILABLE_MODELS: dict[str, str] = {"none": "No model"}
AVAILABLE_MODELS.update({k: v["display_name"] for k, v in MODEL_SPECS.items()})

# ── ASR model catalog ────────────────────────────────────────────────────────
# Both models perform native automatic language detection across 25 European
# languages (including Bulgarian and English) and produce word timestamps.

DEFAULT_ASR_MODEL_KEY = "parakeet-tdt-0.6b-v3-int8"

ASR_MODEL_SPECS: dict[str, dict] = {
    "parakeet-tdt-0.6b-v3-int8": {
        "task": "asr",
        "display_name": "Parakeet TDT 0.6B v3 (INT8)",
        "backend": "parakeet_onnx",
        "repo_id": "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "files": [
            "nemo128.onnx",
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
            "vocab.txt",
        ],
        "approx_size_mb": 671,
        "languages": "25 EU (BG, EN) · auto-LID",
        "description": "NVIDIA Parakeet TDT 0.6B v3 quantized to INT8 (ONNX Runtime).",
    },
    "transcribepsy2-0.6b-int8": {
        "task": "asr",
        "display_name": "TranscribePsy2 0.6B (INT8)",
        "backend": "nemo_tdt_split_onnx",
        "repo_id": "mujoosmanovic/sherpa-onnx-transcribepsy2-0.6b-int8",
        "files": [
            "nemo128.onnx",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
        ],
        "file_repos": {
            "nemo128.onnx": "istupakov/parakeet-tdt-0.6b-v3-onnx",
        },
        "sha256": {
            "nemo128.onnx": "a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f",
            "encoder.int8.onnx": "9c151ac1f44186614aa364ecaabe2f17c8a0990768b45e19c14d9927cb9f1b42",
            "decoder.int8.onnx": "88e64520b7532c838bddc4e16a988e802fe4f26fa010c33ed8e221c6f25eb576",
            "joiner.int8.onnx": "caad1696d3048085b9d4fcd731204f7bd3fa9200b1d6c687629f4df266e39ada",
            "tokens.txt": "7950792005582ef269b6aeead5753899b6f87d40b006abdc7729141325fe9927",
        },
        "approx_size_mb": 671,
        "languages": "25 EU (BG, EN) · auto-LID",
        "description": "QVAC Parakeet-v3 fine-tune with improved BG/EN accuracy (ONNX Runtime INT8).",
    },
}

MANAGED_MODEL_SPECS: dict[str, dict] = {
    **ASR_MODEL_SPECS,
}


def get_managed_model_specs(task: str | None = None) -> dict[str, dict]:
    """Return catalog specs for downloadable/selectable models, optionally filtered by task."""
    if task is None:
        return dict(MANAGED_MODEL_SPECS)
    return {k: v for k, v in MANAGED_MODEL_SPECS.items() if v.get("task") == task}


def get_resolution_for_model(
    model_key: str,
    override: tuple[int, int] | None = None,
) -> tuple[int, int]:
    spec = MODEL_SPECS.get(model_key)
    if not spec or not spec.get("vision"):
        raise ValueError(f"Model {model_key!r} is not a vision model or does not exist")

    allowed = spec.get("allowed_resolutions", [])
    if override is not None:
        if allowed and override not in allowed:
            raise ValueError(
                f"Resolution {override[0]}x{override[1]} not in allowed set for {model_key}. "
                f"Allowed: {allowed}"
            )
        return override

    default = spec.get("default_resolution")
    if default is None:
        raise ValueError(
            f"No default_resolution configured for {model_key!r}. "
            f"Run scripts/probe_preprocessor_resolutions.py and fill in the config."
        )
    return default

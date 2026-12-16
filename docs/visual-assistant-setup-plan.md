# Visual Assistant Initial Setup — Architecture & Implementation Plan

> Issue: TriageTree `hwtsxske` (*Vii › Research › Initial visual assistant setup*)
> Repos touched: `vii-assistant` (primary), `sivkit` (minimal branch helpers on `Repository`)
> Remote compute: `desk` (RTX 4060 Ti 16 GB VRAM, GTX 1070 8 GB, 70 GB RAM, `vii-inference.service` on ZeroTier `172.30.10.145:8008`)

---

## 1. Goals & Constraints

1. **Purely visual interoperability layer**: Interact with social media UIs (Facebook feed, Reddit, notifications, Messenger) *only* through screenshots and synthetic mouse/wheel/keyboard input—no HTML parsing, no DOM scraping, no JS injection, no browser extensions.
2. **Human-in-the-loop assistive safety**: Small test batches (5–10 posts per round), conservative pacing, and an explicit **State Assessment Gate** that immediately detects CAPTCHA / bot-detection / login walls, pauses automation, and alerts the human to intervene manually. Never bypass or solve CAPTCHAs.
3. **Zero broken live services on `desk`**: `vii-inference.service` currently serves live voice dictation (`/transcribe`) and TTS (`/tts`). All `desk` code changes are edited locally, synced via the existing VS Code `rsync` task, and tested safely without breaking ASR/TTS or `LlamaModelProxy`.
4. **Zero weird dependencies**: Use only packages already installed on local `dev_venv` (`PySide6.QtWebEngineWidgets`, `Pillow`, `numpy`, `cv2`, `httpx`, `fastapi`, `sivkit`) and on `desk` (`torch 2.12.0+cu130`, `transformers 5.10.0.dev0`, `safetensors`, `qwen_vl_utils`, `fastapi`, `httpx`, `Pillow`). No `peft`, `bitsandbytes`, `unsloth`, `playwright`, or obscure third-party libraries needed.
5. **Composable workflows + SivKit VCS trajectories + Self-Distillation (OPSD) LoRA**:
   - Modular visual workflow primitives so new tasks (e.g. notifications or Messenger) take minimal code.
   - Trajectories archived as SivKit VCS branches (`SqliteVcsAdapter` + `BlobStore` for screenshots/crops) using `assistant/model/trajectory.py` entities.
   - Real bf16 LoRA self-distillation pipeline (inference model vs. privileged model, inspired by GUI-SD / OPSD) trialed end-to-end on `desk`.

---

## 2. Model Choice & `desk` Inference Enhancements

### 2.1 Candidate 4B Dense VLMs (Already Cached on `desk`)
We reject fine-tuning the quantized 35B MoE GGUF (`Qwen3.6-35B-A3B` / `Qwen4-35B-A3B`): GGUF is inference-only and 35B MoE cannot be cleanly bf16-LoRA-trained in 16 GB VRAM. Instead, `desk` already caches three strong 4B dense VLMs:

| Model Key | HF Repo | Disk | Arch | Notes |
|---|---|---|---|---|
| `gui_owl_1_5_4b` | `mPLUG/GUI-Owl-1.5-4B-Instruct` | 8.3 GB | `Qwen3VLForConditionalGeneration` | GUI-agent specialist, 0–1000 `xyxy` grid, standard `DynamicCache` |
| `qwen3_vl_4b` | `Qwen/Qwen3-VL-4B-Instruct` | 8.3 GB | `Qwen3VLForConditionalGeneration` | Strong general OCR + grounding, 0–1000 `xyxy` grid, standard `DynamicCache` |
| `qwen3_5_4b` | `Qwen/Qwen3.5-4B` | 8.8 GB | `Qwen3_5ForConditionalGeneration` | Newer Qwen3.5 dense 4B; hybrid Gated DeltaNet + attention cache |

**Decision rule**: Empirically benchmark all three on the objective calibration suite (Phase 4) and pick the winner based on measured State Gate F1, BBox IoU, OCR fidelity, and latency.

**VRAM budget on RTX 4060 Ti (16 GB)**:
- Frozen bf16 base weights: ~8.4–8.8 GB.
- Pure-PyTorch LoRA (`r=16`, attention+MLP projections, ~30M params): ~0.35 GB (weights + AdamW states).
- Gradient checkpointing + microbatch=1 + chunked vocab KL: ~2.5–3.5 GB activations.
- Total peak training VRAM: ~11.5–13.5 GB (fits cleanly in 16 GB bf16 without 4-bit quantization!).

### 2.2 Pure-PyTorch PEFT-Compatible LoRA & Hot-Swapping (`assistant/inference/lora.py`)
- Implement lightweight `LoRALinear(nn.Module)` wrapping target `nn.Linear` layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- Supports `set_enabled(bool)` (enables zero-extra-VRAM toggling between inference LoRA and frozen base/privileged pass!), `merge_scale`, and saving/loading standard PEFT-compatible `adapter_config.json` + `adapter_model.safetensors` under `~/.cache/vii-assistant/adapters/<name>/`.
- Add inference server endpoints:
  - `GET /adapters` — list saved adapters + active adapter.
  - `POST /adapter/load` — hot-attach/swap adapter onto the loaded `ModelManager` without reloading base weights.
  - `DELETE /adapter` — detach adapter (revert to base weights).
- Fix `ModelManager._select_dtype` to default to `torch.bfloat16` on bf16-capable CUDA GPUs (RTX 4060 Ti = Ada Lovelace, native bf16), avoiding fp16 overflow in Qwen3-VL vision layers and matching training dtype.

### 2.3 Explicit Context / KV-Prefix Checkpoint Cache (`assistant/inference/kv_cache.py`)
- Many visual workflow calls reuse the same system prompt and screenshot across multiple sub-questions (e.g., State Gate → Post Detection on the **same** screenshot). To ensure genuine prefix sharing, workflow prompts place the **shared system instructions and shared image first**, and the varying task question *after* the image.
- Add `POST /vlm/generate` (stateless/checkpointed multimodal generation endpoint on `vii-inference`) supporting:
  - `messages`, `images` (base64 PNG/JPEG), `generation_params`, `chat_template_params`
  - `checkpoint_id: str | None` (reuse a named KV prefix checkpoint if the compiled prefix matches)
  - `save_checkpoint_id: str | None` (save the prompt's prefilled KV cache up to `prefix_len - 1` tokens, leaving 1 token to replay cleanly, or full shared image prefix before question)
  - `DELETE /vlm/checkpoints/{checkpoint_id}` and `GET /vlm/checkpoints`
- **Hard correctness & safety invariants (incorporated from Codex Astra review)**:
  1. **M-RoPE / `rope_deltas` isolation**: `Qwen3VLForConditionalGeneration` stores `rope_deltas` on the shared model instance. Every checkpoint stores `(model_key, adapter_revision, prefix_input_ids, image_grid_thw, image_hashes, prefix_len, rope_deltas, past_key_values)`. Before continuation, `ModelManager` acquires a generation lock, clones `past_key_values` + `rope_deltas`, restores `model.rope_deltas`, passes explicit `cache_position` and `position_ids` for the suffix tokens, and clears/isolates model-global state across requests.
  2. **Supported architectures only**: Enabled strictly for verified `Qwen3VLForConditionalGeneration` (`DynamicCache`). Hybrid recurrent models (`Qwen3_5ForConditionalGeneration`) cleanly bypass (`cache_hit: false, cache_reason: "unsupported_cache_type"`).
  3. **Byte-capped memory budget**: Each Qwen3-VL bf16 KV token costs 144 KiB (~576 MiB per 4,096 tokens). Store checkpoints offloaded to CPU RAM (64 GB available on `desk`) with an explicit byte cap (default 2 GiB CPU / 1 active GPU clone at a time), evicting LRU entries deterministically.
  4. **Event-loop safety for live `/transcribe` & `/tts`**: Move synchronous `model.generate()` and prefill inside `ModelManager` onto `asyncio.to_thread(...)`, serialized by an `asyncio.Lock` shared with model/adapter load/unload so `/transcribe` and `/tts` are never blocked on the FastAPI event loop.
  5. **Mandatory live verification**: Test interleaved `A → B → A` and branching `A → Q1` / `A → Q2`, asserting continuation greedy tokens & first-step logits match cold runs within tolerance, and measure actual end-to-end TTFT (including CPU→GPU restore).

---

## 3. Visual-Only Browser Driver (`assistant/visual/driver.py`)

### 3.1 `VisualSurface` Protocol
Abstract async interface strictly enforcing the visual-only contract (no `get_html()`, no `eval_js()`, no CSS selectors):
- `open_url(url: str)`
- `capture() -> CapturedFrame` (PNG bytes, PIL image, `raw_width`, `raw_height`, `logical_width`, `logical_height`, `dpr`, monotonic timestamp)
- `click(x: int, y: int, button: str = "left")` (accepts logical viewport coordinates, DPR-aware)
- `move(x: int, y: int)`
- `scroll(x: int, y: int, delta_y: int, steps: int = 4)`
- `type_text(text: str)`
- `press_key(key: str, modifiers: list[str] | None = None)`
- `wait_visual_settle(min_wait_s: float = 0.4, max_wait_s: float = 4.0, diff_threshold: float = 0.002) -> CapturedFrame`
- `close()`

### 3.2 `QtWebEngineVisualDriver` (Primary Implementation)
- Built on `PySide6.QtWebEngineWidgets` (already in `dev_venv`).
- Persistent `QWebEngineProfile("vii_visual")` stored under `~/.local/share/vii-assistant/visual_browser_profile` using **ordinary QtWebEngine identity** (no UA spoofing).
- **Capture**: `QWebEngineView.grab()` on the Qt GUI thread → records raw pixel size, logical viewport size, and `devicePixelRatioF()` so all VLM 0–1000 bbox crops use raw pixels while synthetic Qt clicks/wheels use logical coordinates.
- **Synthetic Input**: Resolves the active render child widget (verifying `focusProxy()` / child `QOpenGLWidget` / `RenderWidgetHostViewQt`), ensures focus, and dispatches matched `MouseButtonPress`/`MouseButtonRelease`, `QWheelEvent`, and `KeyPress`/`KeyRelease` events on the GUI thread. Verified by an automated pixel-change test on a real fixture.
- **Interactive Supervision**: In visible mode, the user can log in or solve any CAPTCHA directly in the same window.
- **Secondary stub (`DesktopWindowDriver`)**: Clean adapter wrapping existing `capture_utils` + `input_control` for an external window later.

---

## 4. Reusable Post Model, Curator Bridge & Composable Workflows

### 4.1 Extracted Content Model (`assistant/visual/models.py`)
Platform-agnostic dataclasses + JSON/Curator serialization:
- `MediaCrop`: `bbox_0_1000`, `pixel_bbox`, `blob_path`, `sha256`, `width`, `height`, `mime`, `caption`
- `ExtractedPost`: `post_key` (normalized hash of author + first 160 chars of body + optional media perceptual hash for cross-scroll dedup), `platform`, `source_name`, `author`, `timestamp_text`, `title`, `body_text`, `media_crops: list[MediaCrop]`, `post_bbox_0_1000`, `screenshot_ref: MediaRef`, `confidence: float`, `extra: dict[str, str]`
- `PageStateAssessment`: `state` (`feed_ready | loading | login_required | captcha_or_bot_check | network_error | modal_popup | end_of_feed | unknown`), `confidence`, `reason`, `suggested_action_bbox` (e.g. dismiss modal)
- `CuratorBridge` (`assistant/visual/curator_bridge.py`):
  - Always writes a local JSONL + cropped media manifest per run.
  - Optionally pushes each extracted post to Curator via `POST /push` (reusing `assistant/curator_client.py`, encoding primary cropped image as `image_b64` and putting `author`, `platform`, `timestamp_text`, `post_key`, and extra crop paths in `metadata`).

### 4.2 Composable Workflow Primitives (`assistant/visual/workflow.py`, `steps.py`, `scroll.py`)
Following the thesis's **focus-mode** finding (small 4B VLMs excel on single-focus visual calls and degrade on monolithic multi-step prompts):

1. **`AssessPageStateStep` & Fail-Closed Input Dispatch Gate**: Single-focus VLM classification of a fresh viewport capture, enforced **directly at input dispatch**.
   - **Fail-Closed Safety Gate**: Only a fresh, positively recognized actionable state (`feed_ready` or `modal_popup` above confidence threshold) authorizes dispatching any click/scroll/type input. Any `captcha_or_bot_check`, `login_required`, `network_error`, `loading`, `unknown`, blank frame, stale frame, malformed VLM output, or low-confidence result **immediately discards queued input, pauses automation, and alerts the human** (`notify-send` + Agent Vision alert banner + terminal bell). Human resume always triggers a fresh capture and fresh state assessment before any input resumes.
2. **`DetectVisiblePostsStep`**: Single-focus VLM detection returning list of visible post bboxes (`[x1, y1, x2, y2]` on 0–1000 grid), completeness (`complete | clipped_top | clipped_bottom`), and media sub-bboxes.
   - Uses the exact same shared image prefix as `AssessPageStateStep` to maximize KV prefix cache hits!
3. **`ExtractPostStep`** (Two-stage Focus Crop):
   - Crops each complete (or newly visible) post bbox from the original full-resolution screenshot using PIL (`qwen_grid_to_original_image` / `scale_qwen_bbox_xyxy`).
   - Runs a focused extraction call on the **cropped post image** (higher effective resolution for small text!) to extract `{author, timestamp_text, title, body_text, image_bboxes_in_crop}`.
   - Maps `image_bboxes_in_crop` back to exact PIL crops of embedded images, saves to `BlobStore`, and builds `ExtractedPost`.
4. **`CalibratedVisualScroller`** (`assistant/visual/scroll.py`):
   - **Multi-band textured visual shift estimation (zero JS)**: Samples multiple textured bands inside the central feed column (avoiding sticky headers/footers and sidebars), rejects low-variance or ambiguous matches (peak-to-second-peak margin check), and requires cross-band agreement on vertical displacement `dy_px`—treating each estimate as an empirical estimate re-measured after every move.
   - **Target-guided scroll**: Calibrates `px_per_unit` on the first probe move, computes target `delta_y` to advance past the last extracted post's bottom `y2_px` while keeping ~60 px overlap, executes smooth wheel ticks in a safe feed zone, waits for visual settle, and re-measures actual shift.
   - **Stalled vs. End-of-feed distinction**: Two consecutive near-zero shift estimates (`abs(dy_px) < 8 px`) yield `stalled` / `uncertain` (triggering loading check or clean stop); `end_of_feed` is reserved for positive visual evidence.
   - **Cross-scroll deduplication**: Combines visual shift tracking + `post_key` fuzzy text matching so partially scrolled or sticky posts are never double-counted.
5. **Composable Workflow Recipes (`assistant/visual/workflows/`)**:
   - `FeedGatherWorkflow`: `OpenUrl` → `WaitSettle` → loop (`AssessPageState` → `DetectVisiblePosts` → `ExtractPost` per new post → `CalibratedScroll`) until `len(posts) >= target_count` (default 5) or `max_steps`.
   - `NotificationsWorkflow`: `OpenUrl` → `AssessPageState` → `LocateAndClick("notifications icon")` → `WaitSettle` → `ScrollAndExtractItems(target_count=5)` — proves low-effort composability for a second workflow!

---

## 5. SivKit VCS Trajectory Archival & Live Agent Vision Inspector

### 5.1 SivKit VCS Branch Helpers & `TrajectoryArchive`
- Add clean, safe multi-branch operations to `sivkit/python/sivkit/storage/repository.py`:
  - `list_branches() -> list[BranchMetadata]`
  - `create_branch(name: str, from_commit_id: str | None = None) -> BranchMetadata`
  - `checkout(branch_name: str) -> None` — hydrates into a fresh `InMemoryStore`, `HashTree`, and commit cache, verifies tip snapshot hash, and swaps atomically.
  - **Branch-safe `reset()`**: Only deletes commits unreachable from all sibling branches (preventing broken parent chains when another branch forked from the reset lineage).
  - **Write-failure-safe `commit()`**: Persists to `_vcs_adapter` before advancing in-memory tip (or cleanly rolls back in-memory store/tree/graph if adapter write raises).
  - Covered by a compact SQLite workflow test in `sivkit/tests/` (fork, interleave commits, reset, close, reopen both branches, verify hashes, simulate write failure).
- In `vii-assistant/assistant/visual/archive.py`:
  - `TrajectoryArchive(root_dir)` enforces single-writer serialization across CLI and inspector, with explicit `branch` parameter on writes, backed by `SqliteVcsAdapter` + `BlobStore`.
  - Uses existing `assistant/model/trajectory.py` entities (`Request`, `Run`, `Message`, `ToolCall`, `ToolResult`, `Review`) + `MediaRef` (no base64 in store/deltas, complying with SivKit ADR 100).
  - Each workflow session creates a new VCS branch (`run/<workflow>/<ts>_<shortid>`); counterfactual/privileged rollouts fork a sibling branch (`privileged/<run_branch>/<step_commit>`).

### 5.2 Live Agent Vision Inspector & Supervision CLI (`assistant/visual/inspector.py`, `cli.py`)
- Lightweight local HTTP+SSE/JSON server (`127.0.0.1:8765`) serving a single self-contained HTML/JS **Agent Vision** page:
  - Live viewport screenshot with drawn post/image bboxes, scroll-anchor line, and calibrated pixel-shift telemetry.
  - High-visibility **HUMAN ACTION REQUIRED (CAPTCHA / LOGIN)** alert banner + `Resume` button (also triggers `notify-send` on Linux desktop).
  - Extracted posts list (cropped images + extracted OCR text + Curator push status).
  - Step log with one-click `Pass` / `Error` + correction input (saved as `Review` entities in SivKit VCS).
- Clean CLI (`vii-visual` / `python -m assistant.visual.cli`):
  - `vii-visual serve-inspector` — launch live Agent Vision dashboard.
  - `vii-visual run-feed --url ... --max-posts 5 --model gui_owl_1_5_4b [--visible] [--push-curator FEED]`
  - `vii-visual run-notifications --url ... --max-items 5 ...`
  - `vii-visual calibrate --models gui_owl_1_5_4b,qwen3_vl_4b,qwen3_5_4b` — run objective visual benchmark suite.
  - `vii-visual export-distill --archive ... --out ...` — export reviewed/failed steps into OPSD self-distillation dataset.

---

## 6. Objective Calibration & Evaluation Suite (`assistant/visual/eval_suite.py`)

Deterministic offline visual benchmark rendered through `QtWebEngineVisualDriver` (headless `offscreen` mode, strictly visual-only perception):
1. **State Gate Scenarios (6 pages)**: normal feed, loading skeleton/spinner, login wall, CAPTCHA/human-verification gate, network error page, cookie/modal overlay. Metrics: accuracy & 100% recall on CAPTCHA/login safety stop.
2. **Post Detection & Image Crop Grounding (synthetic multi-post feed with known ground-truth pixel boxes)**:
   - 8 realistic social posts with varied heights, multi-line text, authors, timestamps, and distinct synthetic photos/charts.
   - Metrics: Post BBox IoU@0.5, Media Crop BBox IoU@0.5, Center-in-Box accuracy (reusing `assistant/experiments/evaluation.py`).
3. **OCR / Text Extraction Fidelity**: Token F1 & normalized edit similarity on author + body text.
4. **End-to-End Scroll & Collect (target = 6 posts across ~3 viewport heights)**:
   - Metrics: post recall, duplicate rate, scroll calibration error (px), total wall time.
5. **KV Prefix Cache Equivalence & Speedup**: Verify greedy output equivalence and measure latency with vs without checkpoint reuse on `desk`.

---

## 7. Self-Distillation (OPSD / GUI-SD) LoRA Training Pipeline (`assistant/training/`)

- **Terminology**: **Inference model** (active LoRA weights, raw observation) vs. **Privileged model** (frozen base weights with LoRA disabled, visually+textually enriched privileged context).
- **Privileged Visual Context (`assistant/training/privileged.py`)**:
  - For grounding/bbox samples: applies **GUI-SD Gaussian soft mask** (fades pixels outside target `gt_bbox` with smooth Gaussian falloff + subtle box outline) + minimal generalizing supervisor hint—never leaks exact coordinate digits so the privileged model retains informative soft-label entropy rather than collapsing to SFT one-hots.
  - For state-gate / extraction / workflow samples: provides concise generalizing supervisor hint + objective error description (without the inference model's wrong answer in context, honoring the user's continuous-learning design!).
- **Training Objective (`assistant/training/self_distill.py`) — revised per Codex Astra review**:
  - Pure PyTorch bf16 LoRA (`r=16, alpha=32`) scoped strictly to named language-model linear layers (`model.language_model.*`), with vision encoder frozen, pixel gradients off, `use_cache=False`, and non-reentrant gradient checkpointing (`use_reentrant=False`).
  - **Exact token alignment & `logits_to_keep` memory bound**:
    1. Sample on-policy completion token IDs $y$ (including EOS handling) once from the current inference adapter under `x`.
    2. Independently compile the student prompt `x` (length $L_{\text{inf}}$) and privileged prompt `x_priv` (length $L_{\text{priv}}$ — deliberately unequal!) and append the **exact same completion token IDs $y$** to both.
    3. Pass `logits_to_keep = len(y) + 1` (slicing hidden states *before* `lm_head` so we NEVER allocate a `[4096, 151936]` fp32 tensor!) and slice the exact completion-predicting rows (`L_inf - 1 + t` and `L_priv - 1 + t` for $t \in [0, |y|-1]$), strictly excluding prompt and padding tokens.
    4. Run the **Privileged model** first under `torch.no_grad()` (`privileged_mode="current_policy"` per GUI-SD by default, with optional `"frozen_base"` toggle) and store detached completion log-probs `log_p_priv` (`[|y|, V]` fp32, ~15–50 MB for coordinate outputs).
    5. Run the **Inference model** with gradients enabled, compute exact full-vocab **entropy-guided Reverse KL** $\sum_t w_t D_{\text{KL}}(P_{\text{inf}}(\cdot \mid x, y_{<t}) \,\|\, P_{\text{priv}}(\cdot \mid x_{\text{priv}}, y_{<t}))$ (prioritizing coordinate digit positions and confident privileged positions per GUI-SD), keeping pure on-policy OPSD (`sft_weight=0.0` default) clean for the trial measurement!
  - **De-risk & live voice safety on `desk`**:
    - First run an isolated 1-step optimizer probe verifying: finite nonzero LoRA gradients, actual LoRA weight change after AdamW step, peak VRAM < 15 GB at max image resolution, and live `/transcribe` + `/tts` responsiveness during GPU load!
    - Split train/eval strictly by **source screen / layout** before generating crops/hints, verify that privileged context measurably improves grounding on the training samples, and report paired before-vs-after metrics on the held-out screens.

---

## 8. Implementation Phases

Each phase has a bounded, reviewable scope:

1. **Phase 1 — Inference Foundations (`vii-assistant/assistant/inference/`)** (~350–450 LOC)
   - `lora.py` (pure-PyTorch PEFT-compatible `LoRALinear`, save/load, enable/disable toggle).
   - `kv_cache.py` (safe `DynamicCache` prefix checkpoint store with strict key validation, tensor cloning, CPU-offload LRU).
   - Wire `bf16` default, `/vlm/generate`, `/vlm/checkpoints`, and `/adapters` endpoints into `model_manager.py` & `server.py`.
   - Unit tests for LoRA math/save/load/toggle and KV cache key matching & cloning.
   - Sync to `desk` via existing `rsync` pattern and verify `/status` + `/transcribe` stay healthy.

2. **Phase 2 — Visual Browser Driver & Scroll Calibration (`vii-assistant/assistant/visual/`)** (~400–500 LOC)
   - `driver.py` (`VisualSurface` protocol + `QtWebEngineVisualDriver` with persistent profile, synthetic Qt events, `grab()`, visual settle detection + `DesktopWindowDriver` stub).
   - `scroll.py` (purely visual OpenCV strip template-matching scroll calibrator + target-guided smooth scroller + stuck/end-of-feed detector).
   - `models.py` & `curator_bridge.py` (`ExtractedPost`, `MediaCrop`, `PageStateAssessment`, local JSONL/blob export + `curator_client` push).
   - Compact workflow test in offscreen QtWebEngine verifying visual capture, synthetic scrolling, and exact pixel-shift calibration.

3. **Phase 3 — SivKit Multi-Branch VCS & Trajectory Archival + Agent Vision (`sivkit`, `vii-assistant/assistant/visual/`)** (~450–550 LOC)
   - Add `list_branches`, `create_branch`, `checkout` to `sivkit/python/sivkit/storage/repository.py` + tests.
   - `archive.py` (`TrajectoryArchive` storing `trajectory.py` entities as SivKit VCS commits/branches + `BlobStore` media).
   - `inspector.py` (live Agent Vision web dashboard with bbox overlays, CAPTCHA/human alert banner + `notify-send`, extracted posts view, and Pass/Error review recording).

4. **Phase 4 — Composable Visual Workflows & Objective Calibration (`vii-assistant/assistant/visual/`)** (~450–550 LOC)
   - `vlm_client.py` (async client for `vii-inference` `/vlm/generate`, `/model`, `/adapter/load`, checkpoint lifecycle).
   - `steps.py` & `workflow.py` (`AssessPageStateStep` with hard CAPTCHA/login gate, `DetectVisiblePostsStep`, two-stage `ExtractPostStep` with PIL cropping, `WorkflowRunner`).
   - `workflows/feed_gather.py` & `workflows/notifications_gather.py` + `cli.py` (`vii-visual`).
   - `eval_suite.py` (offline visual test fixtures + objective metrics).
   - **Live Calibration Run on `desk`**: Benchmark `gui_owl_1_5_4b`, `qwen3_vl_4b`, and `qwen3_5_4b`, record objective metrics, tune prompts/params, and verify KV prefix cache equivalence & speedup.

5. **Phase 5 — Self-Distillation (OPSD / GUI-SD) LoRA Pipeline & Trial Run (`vii-assistant/assistant/training/`)** (~400–500 LOC)
   - `privileged.py` (Gaussian soft-mask visual privileged generator + hint formatter).
   - `self_distill.py` (pure-PyTorch bf16 LoRA OPSD trainer with chunked fp32 entropy-guided reverse KL + optional SFT anchor + `vii-inference` unload/reload orchestration).
   - **Live Trial Run on `desk`**: Export ~15–20 hard/calibration samples, run LoRA self-distillation on RTX 4060 Ti, hot-load adapter into `vii-inference`, and measure before vs. after eval metrics.

6. **Phase 6 — Adversarial Code Review & Final Verification**
   - Delegate adversarial code review on Copilot harness (`claude-opus-5.5` or `gpt-6.2-sol`), fix findings, run full unit + integration test suites, verify `desk` `vii-inference.service` health, and report complete results + next steps for live user login testing.

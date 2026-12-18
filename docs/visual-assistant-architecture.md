# Vii Visual Assistant — System Architecture & Operations Guide

> Purely visual (screenshot + synthetic input + native accessibility hover, zero JS/DOM scraping) social-feed extraction with SivKit VCS trajectory archival, KV-cached local VLM inference on `desk`, Curator ingestion, and a supervised self-distillation & anti-regression improvement loop.

---

## 1. System Topology

The system spans four cooperating components across your local workstation and your `desk` GPU box (RTX 4060 Ti 16 GB):

![Vii Visual Assistant System Topology](diagrams/visual-system-topology.svg)

---

## 2. Per-Frame Execution & Fail-Closed Safety Flow

Every viewport frame goes through a strict visual-only pipeline designed for **KV prefix cache reuse** (same screenshot encoded once for State Gate + Post Detection → `100%` hit rate in production runs) and **fail-closed safety** (recapturing right before every synthetic input so mid-run CAPTCHAs or login walls immediately block input).

![Per-Frame Visual Execution & Safety Flow](diagrams/visual-per-frame-flow.svg)

---

## 3. Supervised Self-Improvement & Anti-Regression Loop

Every run is treated as training and validation telemetry rather than throwaway logs. The Supervisor never bloats prompts blindly and never distills unverified failures:

![Supervised Self-Improvement & Anti-Regression Loop](diagrams/visual-self-improvement-loop.svg)

---

## 4. Validation Lifecycle & Anti-Bloat Strategy

Rather than re-evaluating hundreds of trivial screenshots on every change, `ValidationStore` (`~/.local/share/vii-assistant/visual_policy/validation.db`) tracks per-example statistics (`times_evaluated`, `times_passed`, `consecutive_passes`, `last_status`) across four buckets:

| Bucket | Contents | Run Frequency | Lifecycle Rule |
| :--- | :--- | :--- | :--- |
| **`safety_invariant`** | CAPTCHA, login wall, network error, blank/loading, modal popup | **100% every validation** | **0 regressions allowed** (hard block on promotion) |
| **`hard_regression`** | Real failures caught by supervision (ads, carousels, OCR drift, clipped posts) | **100% every validation** | Graduates to `easy_anchor` after **3 consecutive distinct versions** passing |
| **`boundary_case`** | Tricky passing edge cases (tall charts, Cyrillic text, multi-image grids) | **100% every validation** | Stays permanently in core validation |
| **`easy_anchor`** | Verified passing baseline examples | **Rotating seeded sample** (`N=3`/subtask, or `--full`) | Any failure **immediately demotes** back to `hard_regression` (`streak = 0`) |

---

## 5. On-Disk Layout & Key Modules

```text
/sync/projects/misli/vii-assistant/
├── assistant/
│   ├── inference/                  # Synced to desk (vii-inference.service :8008)
│   │   ├── model_manager.py        # Thread-offloaded VLM + streaming cancel + opt-in LoRA
│   │   ├── kv_cache.py             # Thread-safe 2 GiB LRU KVCheckpointStore + rope_deltas
│   │   ├── lora.py                 # Pure-PyTorch PEFT-compatible fp32 LoRALinear
│   │   └── server.py               # /vlm/generate, /vlm/checkpoints, /adapters, /transcribe, /tts
│   ├── training/                   # Run on desk (RTX 4060 Ti, ~8.9 GB peak VRAM)
│   │   ├── privileged.py           # GUI-SD Gaussian soft mask + minimal hint prompt builder
│   │   └── self_distill.py         # Pure-PyTorch OPSD reverse-KL LoRA trainer (logits_to_keep)
│   ├── model/trajectory.py         # SivKit flat entities: Request, Run, Message, ToolCall, Review
│   └── visual/                     # Local workstation client (dev_venv: `vii-visual`)
│       ├── subtasks.py             # SubtaskSpec contracts, anomaly detectors, reference scorers
│       ├── registry.py             # PolicyVersion DAG + anti-bloat char budgets
│       ├── validation.py           # Stratified ValidationStore + paired promotion gate
│       ├── supervision.py          # audit_branch, replay_step_privileged, LiveSupervisionGate
│       ├── workflow.py             # VisualWorkflowRunner (FeedGather + Notifications)
│       ├── steps.py                # GuardedSurface fail-closed input gate + single-focus steps
│       ├── driver.py               # QtWebEngineVisualDriver (grab + synthetic input + linkHovered)
│       ├── scroll.py               # OpenCV 4-band displacement estimator + bounded scroller
│       ├── archive.py              # Single-writer SivKit multi-branch TrajectoryArchive
│       ├── curator_bridge.py       # Curator Integrations API (raw /files) + offline outbox
│       ├── inspector.py            # Live Agent Vision (:8765) + /api/supervision/*
│       └── cli.py                  # `vii-visual` CLI entrypoint
└── docs/
    ├── diagrams/                          # Standalone SVG architecture diagrams
    ├── visual-assistant-architecture.md   # This visual overview
    ├── visual-supervision-spec.md         # Detailed engineering specification
    └── visual-supervisor-playbook.md      # Runtime instructions for scheduled Copilot Supervisors

~/.local/share/vii-assistant/
├── visual_browser_profile/         # Persistent QtWebEngine cookies/login session
├── visual_trajectories/            # SivKit trajectories.db + content-addressed PNG blobs/
├── visual_policy/                  # registry.json, versions/*.json, validation.db, blobs/
└── curator_outbox.jsonl            # Durable retry queue when Curator (:3333) is offline
```

---

## 6. Quick Operational Cheat Sheet

```bash
# Always run inside dev_venv from vii-assistant/
cd /sync/projects/misli/vii-assistant

# 1. Manual login (saves cookies to persistent Qt profile)
/sync/projects/misli/dev_venv/bin/vii-visual login --url https://www.reddit.com

# 2. Live supervised run (blocks on anomalies for real-time Agent Vision / Supervisor retry)
/sync/projects/misli/dev_venv/bin/vii-visual --verbose run-feed \
  --url https://www.reddit.com --platform reddit --source-name home_feed \
  --max-posts 10 --supervise on-anomaly --push-curator "Reddit (Vii Visual)"

# 3. Audit latest trajectory
/sync/projects/misli/dev_venv/bin/vii-visual audit

# 4. Run privileged counterfactual replay on a flagged step & register hard_regression
/sync/projects/misli/dev_venv/bin/vii-visual replay-privileged \
  --branch <BRANCH> --seq <SEQ> \
  --hint "Skip promoted ads and multi-column suggested-community cards." \
  --register --bucket hard_regression

# 5. Propose concise context version & validate against baseline + safety invariants
/sync/projects/misli/dev_venv/bin/vii-visual policy propose-context \
  --label ad_carousel_fix --subtask detect_visible_posts --prompt-file new_prompt.txt
/sync/projects/misli/dev_venv/bin/vii-visual validate --version <CANDIDATE_ID> --auto-promote

# 6. Export privileged-verified pool for OPSD LoRA training on desk
/sync/projects/misli/dev_venv/bin/vii-visual export-distill --verified-only --out /tmp/opsd_verified.jsonl

# 7. Inspect validation stats, policy history, or flush offline Curator outbox
/sync/projects/misli/dev_venv/bin/vii-visual val-stats --detailed
/sync/projects/misli/dev_venv/bin/vii-visual policy list
/sync/projects/misli/dev_venv/bin/vii-visual flush-curator
```

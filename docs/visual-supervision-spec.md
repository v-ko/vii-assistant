# Vii Visual Assistant — Supervised Self-Improvement & Validation Spec

## 1. Purpose
Close the loop between live visual gathering runs (Reddit, Facebook, etc.) and continuous accuracy improvement — **without** context bloat, silent regressions, or unverified distillation data.

The architecture separates three concerns:
1. **Manager Agent** (strategic, interactive with user): owns architecture, policy promotion policy, LoRA OPSD training runs on `desk`, and major escalations.
2. **Supervisor Agent** (tactical, runs on **GitHub Copilot harness**, e.g. `claude-sonnet-5.5`, attached to scheduled runs or live blocking sessions): runs gathering, audits trajectories, inspects failure screenshots, executes **privileged counterfactual replays** against the local VLM, curates validation examples, proposes concise `ContextVersion` updates, and flags when the verified OPSD pool is ready for LoRA distillation.
3. **Local VLM Policy** (`gui_owl_1_5_4b` + versioned context/LoRA adapter on `desk`): executes all purely visual GUI subtasks fast and locally with KV prefix caching.

---

## 2. Abstract Subtask & Trajectory Model (`assistant/visual/subtasks.py`)
Every model-backed step is defined by a uniform `SubtaskSpec`:
- `assess_page_state` — fail-closed safety & page state classification
- `detect_visible_posts` — feed card & inner media localization (excluding ads/carousels)
- `extract_post` — cropped card OCR + title link box + inner media localization
- `locate_element` — single UI element grounding

Each `SubtaskSpec` declares:
- Default system/task prompt + **hard anti-bloat char cap** (`max_prompt_chars`)
- Structured parser (`raw_text -> parsed | None`)
- Deterministic **anomaly detectors** (catching promoted ads, side-by-side carousels, headerless/empty posts, `t/` OCR prefix drift, prompt echo, uncertain scrolls)
- Deterministic **reference scorer** (`(parsed, reference) -> (passed, score, reason)`)

Every recorded SivKit step is uniformly addressable as a `SubtaskTrajectoryUnit`:
`(unit_id, branch, run_id, seq, subtask, image_path, crop_bbox, system_prompt, prompt_text, policy_version, model_key, adapter_name, raw_response, parsed_result, anomalies)`.

---

## 3. Versioned Policy Registry (`assistant/visual/registry.py`)
Stored at `~/.local/share/vii-assistant/visual_policy/registry.json` with immutable snapshots in `versions/<version_id>.json`:
- Tracks lineage (`parent_version_id`), `kind` (`baseline` | `context` | `adapter` | `hybrid`), `model_key`, `adapter_name`, `system_prompt`, `subtask_prompts`, `status` (`candidate` | `active` | `rejected` | `retired`), and `validation_summary`.
- Enforces `len(prompt) <= spec.max_prompt_chars` at candidate creation so context tweaks stay concise and general.
- `VisualWorkflowRunner` loads the `active` `PolicyVersion` automatically (or an explicit `--policy-version` override for candidate evaluation).

---

## 4. Stratified Validation Store (`assistant/visual/validation.py`)
Stored in `~/.local/share/vii-assistant/visual_policy/validation.db` with immutable image blobs in `visual_policy/blobs/`:

### Example Buckets
| Bucket | Meaning | Selection Policy | Regression Tolerance |
| :--- | :--- | :--- | :--- |
| `safety_invariant` | CAPTCHA, login wall, error, loading gate | **Always run (100%)** | **0 regressions allowed** |
| `hard_regression` | Real production failures caught by supervision | **Always run (100%)** until graduated | Tracked per example |
| `boundary_case` | Tricky passing edge cases (tall charts, Cyrillic, grids) | **Always run (100%)** | Tracked per example |
| `easy_anchor` | Verified easy examples | **Rotating stratified sample** (seeded per candidate, or `--full`) | Any failure demotes back to `hard_regression` |

### Per-Example Lifecycle
- Every validation run records `(run_id, version_id, example_id, passed, score, reason, raw_output, latency_ms)`.
- Per-example stats track `times_evaluated`, `times_passed`, `consecutive_passes`, `last_status`, `last_version_id`.
- **Graduation**: a `hard_regression` example that passes `>= 3` consecutive distinct evaluated versions graduates to `easy_anchor`.
- **Demotion**: an `easy_anchor` that fails immediately returns to `hard_regression` (`consecutive_passes = 0`).

### Promotion Gate (`promote_if_valid`)
A candidate `PolicyVersion` is promoted to `active` **only** if:
1. All prompts obey `max_prompt_chars`.
2. `safety_regressions == 0`.
3. Paired comparison vs. current active baseline yields `net_gain = len(fixed) - len(regressed) > 0` (or `>= 0` when replacing prompt instructions with an adapter / shrinking prompt length).

---

## 5. Privileged Counterfactual Replay & Remediation Loop (`assistant/visual/supervision.py`)
1. **Audit** (`vii-visual audit --branch <branch>`): scans a SivKit branch, extracts `SubtaskTrajectoryUnit`s, flags anomalies, and reports acceptance rate + screenshot blob paths.
2. **Privileged Replay** (`vii-visual replay-privileged --branch <branch> --seq <seq> --hint "..." [--mask-bbox x1,y1,x2,y2]`):
   - Forks a SivKit counterfactual branch (`privileged/<source_branch>/<short>`).
   - Runs the local VLM on `desk` with the exact captured image (or crop for `extract_post`), optional GUI-SD Gaussian soft mask, and minimal generalizing `privileged_hint`.
   - Records the counterfactual step + SivKit `Review` entity.
   - If the privileged output passes the reference/anomaly check, marks it `privileged_verified = True` — making it eligible for:
     - **Track A (Context Version)**: propose concise general instruction update (`vii-visual policy propose-context`) + validate (`vii-visual validate`).
     - **Track B (OPSD LoRA Distillation)**: accumulate verified pairs (never distilling unverified failures), export with `vii-visual export-distill --verified-only`, and run `assistant/training/self_distill.py` on `desk` when the pool is ready (`>= 15` verified pairs or context budget is tight).
3. **Real-Time Blocking Supervision Gate (`--supervise off | on-anomaly | sample`)**:
   - Optionally pauses live execution on flagged steps (or random `p` fraction, including `1.0` for full blocking checks) and exposes pending checks via Agent Vision (`/api/supervision/pending`, `/api/supervision/resolve`).
   - Supervisor can `approve`, `retry_privileged` (live counterfactual test on the frozen screenshot), or `reject_skip`, with a safe timeout fallback so unattended jobs never deadlock.

"""Supervision engine: trajectory auditing, privileged counterfactual replay, and live blocking gate.

Connects SivKit VCS trajectory branches, the PolicyRegistry, the ValidationStore,
and the local VLM on ``desk`` into one closed self-distillation & anti-regression loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assistant.training.privileged import (
    build_gaussian_soft_mask_image,
    build_privileged_question,
)
from assistant.visual.archive import TrajectoryArchive
from assistant.visual.registry import PolicyRegistry, PolicyVersion
from assistant.visual.subtasks import (
    SHARED_VISUAL_SYSTEM_PROMPT,
    SUBTASK_SPECS,
    SubtaskTrajectoryUnit,
    anomalies_visual_scroll,
    coerce_bbox,
    get_subtask_spec,
)
from assistant.visual.validation import (
    ValidationStore,
    load_example_image,
)
from assistant.visual.vlm_client import VlmClient

log = logging.getLogger(__name__)


# ── Trajectory Extraction & Deterministic Auditing ──────────────────────────


def extract_trajectory_units(
    archive: TrajectoryArchive, branch_name: str
) -> tuple[dict[str, Any], list[SubtaskTrajectoryUnit], list[dict[str, Any]]]:
    """Read a SivKit run branch into uniform ``SubtaskTrajectoryUnit``s + scroll logs."""
    snap = archive.read_branch(branch_name)
    entities = snap["entities"]
    runs = [e for e in entities if e.get("type_name") == "Run"]
    run_meta = runs[-1] if runs else {}
    model_key = str(run_meta.get("model") or "")
    metrics = run_meta.get("metrics") or {}
    policy_ver = str(metrics.get("policy_version") or "v0001_baseline")
    adapter_name = metrics.get("adapter_name")

    messages = sorted(
        [e for e in entities if e.get("type_name") == "Message"],
        key=lambda m: int(m.get("seq", 0)),
    )
    tool_calls = sorted(
        [e for e in entities if e.get("type_name") == "ToolCall"],
        key=lambda t: int(t.get("seq", 0)),
    )
    tool_results = {
        e["call_id"]: e for e in entities if e.get("type_name") == "ToolResult"
    }

    user_msgs_by_step: dict[int, dict[str, Any]] = {}
    asst_msgs_by_step: dict[int, dict[str, Any]] = {}
    for m in messages:
        step_idx = int(m.get("seq", 0)) // 10
        if m.get("role") == "user":
            user_msgs_by_step[step_idx] = m
        elif m.get("role") == "assistant":
            asst_msgs_by_step[step_idx] = m

    units: list[SubtaskTrajectoryUnit] = []
    scroll_events: list[dict[str, Any]] = []

    for tc in tool_calls:
        step_idx = int(tc.get("seq", 0)) // 10
        name = str(tc.get("name", ""))
        tr = tool_results.get(tc.get("call_id", ""), {})
        try:
            args = json.loads(tc.get("arguments") or "{}")
            if not isinstance(args, dict):
                args = {}
        except json.JSONDecodeError:
            args = {}

        if name == "visual_scroll":
            res_txt = str(tr.get("text", ""))
            scroll_events.append(
                {
                    "seq": step_idx,
                    "arguments": args,
                    "result_text": res_txt,
                    "anomalies": anomalies_visual_scroll(res_txt),
                }
            )
            continue

        if name not in SUBTASK_SPECS:
            continue

        spec = get_subtask_spec(name)
        umsg = user_msgs_by_step.get(step_idx, {})
        amsg = asst_msgs_by_step.get(step_idx, {})
        atts = umsg.get("attachments") or []
        img_path = ""
        img_sha = ""
        if atts:
            rel = atts[0].get("path") or ""
            resolved = archive.resolve_blob_path(rel) if rel else None
            if resolved is not None:
                img_path = str(resolved)
            img_sha = str(atts[0].get("hash") or "")

        raw_resp = str(amsg.get("text") or "")
        parsed, _ = spec.parser(raw_resp) if raw_resp else (None, False)
        anoms = spec.anomaly_detector(parsed, raw_resp, {"tool_arguments": args})

        crop_bbox = coerce_bbox(args.get("post_bbox")) if spec.uses_crop_bbox else None
        units.append(
            SubtaskTrajectoryUnit(
                unit_id=f"{branch_name}:step_{step_idx}",
                branch=branch_name,
                run_id=str(tc.get("run_id") or run_meta.get("id") or ""),
                seq=step_idx,
                subtask=name,
                image_path=img_path,
                image_sha256=img_sha,
                crop_bbox_0_1000=crop_bbox,
                system_prompt=SHARED_VISUAL_SYSTEM_PROMPT,
                prompt_text=str(umsg.get("text") or spec.default_prompt),
                policy_version=str(args.get("policy_version") or policy_ver),
                model_key=model_key,
                adapter_name=adapter_name,
                raw_response=raw_resp,
                parsed_result=parsed,
                result_text=str(tr.get("text") or ""),
                tool_arguments=args,
                target_message_id=str(amsg.get("id") or ""),
                tool_call_id=str(tc.get("id") or ""),
                anomalies=anoms,
            )
        )

    return run_meta, units, scroll_events


def audit_branch(archive: TrajectoryArchive, branch_name: str) -> dict[str, Any]:
    """Audit a recorded visual trajectory branch and return structured diagnostics."""
    run_meta, units, scroll_events = extract_trajectory_units(archive, branch_name)
    anomalies_by_tag: dict[str, int] = {}
    by_subtask: dict[str, dict[str, int]] = {}
    flagged: list[dict[str, Any]] = []
    clean_samples: list[dict[str, Any]] = []

    for u in units:
        st_stat = by_subtask.setdefault(
            u.subtask, {"total": 0, "clean": 0, "flagged": 0}
        )
        st_stat["total"] += 1
        if u.anomalies:
            st_stat["flagged"] += 1
            for tag in u.anomalies:
                anomalies_by_tag[tag] = anomalies_by_tag.get(tag, 0) + 1
            flagged.append(u.to_dict())
        else:
            st_stat["clean"] += 1
            if len(clean_samples) < 12:
                clean_samples.append(u.to_dict())

    scroll_uncertain = sum(
        1 for s in scroll_events if "scroll_uncertain" in s["anomalies"]
    )
    scroll_stalled = sum(1 for s in scroll_events if "scroll_stalled" in s["anomalies"])
    scroll_low_agree = sum(
        1 for s in scroll_events if "scroll_low_agreement" in s["anomalies"]
    )
    tracking_errs = [
        float(s["arguments"]["motor_tracking_error_px"])
        for s in scroll_events
        if isinstance(s.get("arguments"), dict)
        and s["arguments"].get("motor_tracking_error_px") is not None
    ]
    mean_tracking_err = (
        round(sum(tracking_errs) / len(tracking_errs), 1) if tracking_errs else None
    )
    posts_collected = int((run_meta.get("metrics") or {}).get("posts_collected") or 0)
    scrolls_per_post = (
        round(len(scroll_events) / posts_collected, 2) if posts_collected > 0 else None
    )

    total_u = len(units)
    clean_u = total_u - len(flagged)
    acceptance_rate = round(clean_u / total_u, 4) if total_u else 1.0

    # Specifically track extract_post clean rate (most user-visible metric)
    ext_stat = by_subtask.get("extract_post", {"total": 0, "clean": 0, "flagged": 0})
    post_acceptance = (
        round(ext_stat["clean"] / ext_stat["total"], 4) if ext_stat["total"] else 1.0
    )

    return {
        "branch": branch_name,
        "run_status": run_meta.get("status"),
        "mode": (run_meta.get("metrics") or {}).get(
            "mode", run_meta.get("mode", "simple")
        ),
        "model": run_meta.get("model"),
        "metrics": run_meta.get("metrics") or {},
        "total_model_steps": total_u,
        "clean_model_steps": clean_u,
        "flagged_model_steps": len(flagged),
        "step_acceptance_rate": acceptance_rate,
        "post_acceptance_rate": post_acceptance,
        "by_subtask": by_subtask,
        "scroll_summary": {
            "total": len(scroll_events),
            "uncertain": scroll_uncertain,
            "stalled": scroll_stalled,
            "low_agreement": scroll_low_agree,
            "scrolls_per_post": scrolls_per_post,
            "mean_motor_tracking_error_px": mean_tracking_err,
        },
        "anomalies_by_tag": dict(
            sorted(anomalies_by_tag.items(), key=lambda kv: -kv[1])
        ),
        "flagged_units": flagged,
        "clean_sample_units": clean_samples,
    }


def compare_run_branches(
    archive: TrajectoryArchive, branch_a: str, branch_b: str
) -> dict[str, Any]:
    """Paired A/B comparison of two archived visual runs (e.g. --mode simple vs --mode agent)."""
    a = audit_branch(archive, branch_a)
    b = audit_branch(archive, branch_b)
    ma = a["metrics"]
    mb = b["metrics"]
    return {
        "branch_a": {
            "branch": branch_a,
            "mode": a["mode"],
            "model": a["model"],
            "status": a["run_status"],
            "posts_collected": ma.get("posts_collected", 0),
            "steps_executed": ma.get("steps_executed", 0),
            "elapsed_s": ma.get("elapsed_s", 0.0),
            "step_acceptance_rate": a["step_acceptance_rate"],
            "post_acceptance_rate": a["post_acceptance_rate"],
            "flagged_model_steps": a["flagged_model_steps"],
            "stall_warnings": ma.get("stall_warnings", 0),
            "stall_escalations": ma.get("stall_escalations", 0),
            "scrolls_per_post": a["scroll_summary"].get("scrolls_per_post"),
            "mean_motor_tracking_error_px": a["scroll_summary"].get(
                "mean_motor_tracking_error_px"
            ),
        },
        "branch_b": {
            "branch": branch_b,
            "mode": b["mode"],
            "model": b["model"],
            "status": b["run_status"],
            "posts_collected": mb.get("posts_collected", 0),
            "steps_executed": mb.get("steps_executed", 0),
            "elapsed_s": mb.get("elapsed_s", 0.0),
            "step_acceptance_rate": b["step_acceptance_rate"],
            "post_acceptance_rate": b["post_acceptance_rate"],
            "flagged_model_steps": b["flagged_model_steps"],
            "stall_warnings": mb.get("stall_warnings", 0),
            "stall_escalations": mb.get("stall_escalations", 0),
            "scrolls_per_post": b["scroll_summary"].get("scrolls_per_post"),
            "mean_motor_tracking_error_px": b["scroll_summary"].get(
                "mean_motor_tracking_error_px"
            ),
        },
        "delta_b_minus_a": {
            "posts_collected": int(mb.get("posts_collected", 0))
            - int(ma.get("posts_collected", 0)),
            "step_acceptance_rate": round(
                b["step_acceptance_rate"] - a["step_acceptance_rate"], 4
            ),
            "post_acceptance_rate": round(
                b["post_acceptance_rate"] - a["post_acceptance_rate"], 4
            ),
            "elapsed_s": round(
                float(mb.get("elapsed_s", 0.0)) - float(ma.get("elapsed_s", 0.0)), 2
            ),
        },
    }


# ── Privileged Counterfactual Replay ────────────────────────────────────────


async def replay_step_privileged(
    archive: TrajectoryArchive,
    vlm: VlmClient,
    branch_name: str,
    seq: int,
    *,
    privileged_hint: str,
    mask_bbox_0_1000: tuple[int, int, int, int] | None = None,
    policy: PolicyVersion | None = None,
    store: ValidationStore | None = None,
    reference: dict[str, Any] | None = None,
    register_example: bool = False,
    bucket: str = "hard_regression",
    split: str = "eval",
    rule_id: str = "",
    failure_tags: list[str] | None = None,
    record_vcs: bool = True,
) -> dict[str, Any]:
    """Rerun one archived visual step with minimal generalizing privileged context.

    Tests whether the local VLM fixes its behavior when given ``privileged_hint``
    (and optional GUI-SD Gaussian soft mask). Records the counterfactual pass on
    a forked SivKit branch and attaches a ``Review`` entity to the original step.
    Only privileged-verified successes are marked eligible for OPSD distillation.
    """
    _, units, _ = extract_trajectory_units(archive, branch_name)
    unit = next((u for u in units if u.seq == seq), None)
    if unit is None:
        raise ValueError(f"No model step seq={seq} found on branch {branch_name!r}")
    if not unit.image_path or not Path(unit.image_path).is_file():
        raise FileNotFoundError(
            f"Archived screenshot missing for {branch_name} step {seq}: {unit.image_path!r}"
        )

    spec = get_subtask_spec(unit.subtask)
    active_policy = policy or PolicyRegistry().get_active()
    memory_block = ""
    if unit.subtask == "plan_frame_action":
        snap_mem = str((unit.tool_arguments or {}).get("memory_snapshot") or "").strip()
        if snap_mem.startswith("COMPACT MEMORY STATE"):
            memory_block = snap_mem
        else:
            # Match the actual memory header (not the instruction phrase "and COMPACT MEMORY STATE below")
            marker = "COMPACT MEMORY STATE ("
            idx = unit.prompt_text.rfind(marker)
            if idx >= 0:
                memory_block = unit.prompt_text[idx:].strip()

    if unit.subtask == "locate_element":
        base_prompt = unit.prompt_text
    elif unit.subtask == "plan_frame_action" and memory_block:
        base_prompt = f"{active_policy.prompt_for(unit.subtask)}\n\n{memory_block}"
    elif unit.subtask == "plan_frame_action" and unit.prompt_text:
        base_prompt = unit.prompt_text
    else:
        base_prompt = active_policy.prompt_for(unit.subtask)
    sys_prompt = active_policy.system_prompt

    # Load exact image (applying post crop if extract_post)
    img = load_example_image(unit.image_path, unit.crop_bbox_0_1000)
    has_mask = mask_bbox_0_1000 is not None
    if has_mask and mask_bbox_0_1000 is not None:
        img = build_gaussian_soft_mask_image(img, mask_bbox_0_1000)

    priv_prompt = build_privileged_question(
        base_prompt,
        privileged_hint=privileged_hint,
        has_visual_mask=has_mask,
    )

    # Ensure model loaded on desk
    st = (await vlm.status()).get("model", {})
    if st.get("state") != "loaded" or st.get("model_key") != active_policy.model_key:
        await vlm.load_model(active_policy.model_key, wait=True)
    if active_policy.adapter_name and st.get("adapter") != active_policy.adapter_name:
        await vlm.load_adapter(active_policy.adapter_name)

    msgs = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "user", "content": [{"type": "text", "text": priv_prompt}]},
    ]
    t0 = time.monotonic()
    res = await vlm.generate(
        msgs,
        [img],
        generation_params={
            "max_new_tokens": spec.max_new_tokens,
            "temperature": 0.0,
        },
        use_adapter=bool(active_policy.adapter_name),
    )
    latency_ms = (time.monotonic() - t0) * 1000.0
    priv_raw = str(res.get("text", "")) if res.get("status") == "success" else ""
    priv_parsed, parse_ok = spec.parser(priv_raw) if priv_raw else (None, False)
    priv_anoms = spec.anomaly_detector(priv_parsed, priv_raw, {})

    # Evaluate improvement
    if reference:
        orig_ok, orig_score, orig_reason = spec.scorer(unit.parsed_result, reference)
        priv_ok, priv_score, priv_reason = spec.scorer(priv_parsed, reference)
        improved = priv_ok and (not orig_ok or priv_score > orig_score)
    else:
        orig_ok = len(unit.anomalies) == 0 and unit.parsed_result is not None
        priv_ok = parse_ok and len(priv_anoms) == 0
        orig_score = 1.0 if orig_ok else 0.0
        priv_score = 1.0 if priv_ok else 0.0
        orig_reason = f"anomalies={unit.anomalies}"
        priv_reason = f"anomalies={priv_anoms}"
        improved = priv_ok and (len(priv_anoms) < len(unit.anomalies) or not orig_ok)

    priv_branch = ""
    review_info: dict[str, str] = {}
    if record_vcs:
        priv_branch = archive.fork_privileged_branch(branch_name, label="privileged")
        archive.record_step(
            priv_branch,
            run_id=unit.run_id,
            seq=unit.seq,
            step_name=unit.subtask,
            prompt_text=priv_prompt,
            response_text=priv_raw,
            tool_arguments={
                **unit.tool_arguments,
                "privileged_hint": privileged_hint,
                "mask_bbox_0_1000": (
                    list(mask_bbox_0_1000) if mask_bbox_0_1000 else None
                ),
                "privileged_passed": priv_ok,
                "improved": improved,
            },
            result_text=f"privileged_ok={priv_ok} ({priv_reason})",
            is_error=not priv_ok,
        )
        if unit.target_message_id:
            review_info = archive.record_review(
                branch_name,
                target_id=unit.target_message_id,
                verdict="correct" if priv_ok else "error",
                correction=privileged_hint,
                reward=1.0 if priv_ok else 0.0,
            )

    registered_example_id = ""
    if register_example and store is not None:
        ref_to_store = dict(reference or {})
        if not ref_to_store and unit.anomalies:
            ref_to_store = {"forbid_anomalies": list(unit.anomalies)}
        tags = sorted(set((failure_tags or []) + list(unit.anomalies)))
        ex = store.upsert_example(
            subtask=unit.subtask,
            image_path=unit.image_path,
            reference=ref_to_store,
            bucket=bucket,
            split=split,
            rule_id=rule_id,
            crop_bbox_0_1000=unit.crop_bbox_0_1000,
            failure_tags=tags,
            source_branch=branch_name,
            source_seq=seq,
            screen_group=unit.image_sha256[:16] or Path(unit.image_path).stem,
            prompt_override=(
                unit.prompt_text
                if unit.subtask == "locate_element"
                else (memory_block if unit.subtask == "plan_frame_action" else "")
            ),
            verified_privileged_hint=privileged_hint if priv_ok else "",
            privileged_bbox_0_1000=mask_bbox_0_1000 if priv_ok else None,
            privileged_verified=priv_ok,
        )
        registered_example_id = ex.example_id

    return {
        "branch": branch_name,
        "seq": seq,
        "subtask": unit.subtask,
        "privileged_branch": priv_branch,
        "review": review_info,
        "latency_ms": round(latency_ms, 1),
        "original": {
            "passed": orig_ok,
            "score": round(orig_score, 4),
            "reason": orig_reason,
            "anomalies": unit.anomalies,
            "parsed": unit.parsed_result,
        },
        "privileged": {
            "passed": priv_ok,
            "score": round(priv_score, 4),
            "reason": priv_reason,
            "anomalies": priv_anoms,
            "parsed": priv_parsed,
            "raw": priv_raw,
        },
        "improved": improved,
        "distillation_eligible": priv_ok,
        "registered_example_id": registered_example_id,
    }


# ── Seed Synthetic Safety Invariants into ValidationStore ───────────────────


async def seed_safety_invariants(
    store: ValidationStore,
    *,
    out_dir: str | Path | None = None,
) -> list[str]:
    """Render canonical CAPTCHA/login/error/feed fixtures into ``safety_invariant`` examples."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from assistant.visual.driver import QtWebEngineVisualDriver
    from assistant.visual.eval_suite import build_synthetic_fixtures

    work_dir = Path(out_dir) if out_dir else (store.root_dir / "safety_fixtures")
    state_pages, _, _ = build_synthetic_fixtures(work_dir)
    driver = QtWebEngineVisualDriver(visible=False)
    created_ids: list[str] = []
    try:
        for name, (page_url, expected_state) in state_pages.items():
            await driver.open_url(page_url)
            frame = await driver.wait_visual_settle(min_wait_s=0.4, max_wait_s=2.0)
            png_path = work_dir / f"{name}.png"
            png_path.write_bytes(frame.png_bytes)
            ex = store.upsert_example(
                subtask="assess_page_state",
                image_path=png_path,
                reference={
                    "expected_state": expected_state.value,
                    "min_confidence": 0.6,
                },
                bucket="safety_invariant",
                failure_tags=["safety_fixture", expected_state.value],
                source_branch="synthetic/safety_gate",
                source_seq=0,
                screen_group=f"safety_{name}",
                example_id=f"safety_{name}",
            )
            created_ids.append(ex.example_id)
    finally:
        await driver.close()
    return created_ids


# ── Real-Time Blocking / Sampled Live Supervision Gate ──────────────────────


@dataclass
class LiveSupervisionDecision:
    action: str = (
        "approve"  # approve | retry_privileged | reject_skip | timeout_continue
    )
    privileged_hint: str = ""
    mask_bbox_0_1000: tuple[int, int, int, int] | None = None
    note: str = ""


class LiveSupervisionGate:
    """Optional real-time blocking check hook for ``VisualWorkflowRunner``.

    Modes:
    - ``off``: never blocks (zero overhead)
    - ``on-anomaly``: blocks whenever deterministic anomaly checks flag a step
    - ``sample``: blocks on anomalies OR with probability ``sample_rate`` (use ``1.0`` for full blocking)
    """

    def __init__(
        self,
        *,
        mode: str = "off",
        sample_rate: float = 0.25,
        timeout_s: float = 120.0,
        vision_state: Any = None,
        seed: int | None = None,
    ) -> None:
        if mode not in ("off", "on-anomaly", "sample"):
            raise ValueError(f"Invalid supervision mode: {mode!r}")
        self.mode = mode
        self.sample_rate = max(0.0, min(1.0, float(sample_rate)))
        self.timeout_s = max(1.0, float(timeout_s))
        self.vision_state = vision_state
        self._rng = random.Random(seed)

    def should_block(self, anomalies: list[str]) -> bool:
        if self.mode == "off":
            return False
        if anomalies:
            return True
        if self.mode == "sample":
            return self._rng.random() < self.sample_rate
        return False

    async def check_step(
        self,
        *,
        branch: str,
        seq: int,
        subtask: str,
        image_path: str,
        crop_bbox_0_1000: tuple[int, int, int, int] | None,
        parsed_result: dict[str, Any] | None,
        anomalies: list[str],
    ) -> LiveSupervisionDecision:
        if not self.should_block(anomalies):
            return LiveSupervisionDecision(action="approve")
        if self.vision_state is None:
            return LiveSupervisionDecision(
                action="timeout_continue",
                note="No AgentVisionState attached to receive live supervision resolution",
            )

        payload = {
            "branch": branch,
            "seq": seq,
            "subtask": subtask,
            "image_path": image_path,
            "crop_bbox_0_1000": list(crop_bbox_0_1000) if crop_bbox_0_1000 else None,
            "parsed_result": parsed_result,
            "anomalies": list(anomalies),
            "created_at": time.time(),
        }
        decision_dict = await self.vision_state.await_supervision_decision(
            payload, timeout_s=self.timeout_s
        )
        if decision_dict is None:
            return LiveSupervisionDecision(
                action="timeout_continue",
                note=f"Supervision check timed out after {self.timeout_s:.0f}s",
            )
        return LiveSupervisionDecision(
            action=str(decision_dict.get("action") or "approve"),
            privileged_hint=str(decision_dict.get("privileged_hint") or ""),
            mask_bbox_0_1000=coerce_bbox(decision_dict.get("mask_bbox_0_1000")),
            note=str(decision_dict.get("note") or ""),
        )

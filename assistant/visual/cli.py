"""CLI entrypoint (``vii-visual``) for visual workflows, supervision, validation, and policy versions."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import threading
from pathlib import Path
from typing import Any

import click
import uvicorn

from assistant.visual.archive import DEFAULT_ARCHIVE_DIR, TrajectoryArchive
from assistant.visual.curator_bridge import CuratorBridge
from assistant.visual.driver import QtWebEngineVisualDriver
from assistant.visual.inspector import (
    AgentVisionState,
    create_inspector_app,
    run_inspector_server,
)
from assistant.visual.registry import DEFAULT_POLICY_DIR, PolicyRegistry
from assistant.visual.supervision import (
    LiveSupervisionGate,
    audit_branch,
    compare_run_branches,
    replay_step_privileged,
    seed_safety_invariants,
)
from assistant.visual.validation import (
    ValidationStore,
    evaluate_policy_on_examples,
    validate_and_maybe_promote,
)
from assistant.visual.vlm_client import DEFAULT_INFERENCE_URL, VlmClient
from assistant.visual.workflow import VisualWorkflowRunner

log = logging.getLogger(__name__)


def _pick_available_port(
    host: str, preferred: int, *, max_tries: int = 10
) -> int | None:
    """Return ``preferred`` if free, else the next free port in range, else ``None``."""
    for candidate in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return None


def _parse_bbox_opt(raw: str | None) -> tuple[int, int, int, int] | None:
    if not raw:
        return None
    parts = [int(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise click.BadParameter("Expected 4 comma-separated integers: x1,y1,x2,y2")
    return (parts[0], parts[1], parts[2], parts[3])


@click.group()
@click.option("--verbose", is_flag=True, help="Enable INFO logging.")
def main(verbose: bool) -> None:
    """Vii Visual Assistant CLI."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@main.command("inspect")
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
@click.option("--branch", default="", help="Branch name (defaults to latest run).")
def inspect_trace(archive_dir: str, branch: str) -> None:
    """Print a concise trace of a recorded SivKit VCS visual trajectory."""
    archive = TrajectoryArchive(archive_dir)
    try:
        branches = archive.list_branches()
        if not branches:
            click.echo("No recorded trajectory branches found.")
            return
        target = branch or branches[-1]["name"]
        snap = archive.read_branch(target)
        click.echo(f"Branch: {target} (commits={snap['commit_count']})")
        entities = snap["entities"]
        runs = [e for e in entities if e.get("type_name") == "Run"]
        if runs:
            click.echo(
                f"Run: status={runs[-1].get('status')} model={runs[-1].get('model')} metrics={runs[-1].get('metrics')}"
            )
        tcs = sorted(
            [e for e in entities if e.get("type_name") == "ToolCall"],
            key=lambda x: x["seq"],
        )
        trs = {e["call_id"]: e for e in entities if e.get("type_name") == "ToolResult"}
        for tc in tcs:
            tr = trs.get(tc["call_id"], {})
            click.echo(
                f"  step {tc['seq'] // 10:02d} | {tc['name']:<22} | {tc['arguments']} -> {tr.get('text', '')}"
            )
    finally:
        archive.close()


@main.command("audit")
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
@click.option(
    "--branch", default="", help="Run branch to audit (defaults to latest run/*)."
)
@click.option("--json-out", is_flag=True, help="Emit full machine-readable JSON audit.")
def audit_run(archive_dir: str, branch: str, json_out: bool) -> None:
    """Audit a recorded visual trajectory for anomalies and acceptance rate."""
    archive = TrajectoryArchive(archive_dir)
    try:
        run_branches = [
            b["name"] for b in archive.list_branches() if b["name"].startswith("run/")
        ]
        if not run_branches:
            click.echo("No recorded run/* branches found.")
            return
        target = branch or run_branches[-1]
        report = audit_branch(archive, target)
        if json_out:
            click.echo(json.dumps(report, indent=2, ensure_ascii=False))
            return
        click.echo(
            f"Audit: {report['branch']} (status={report['run_status']}, model={report['model']})"
        )
        click.echo(
            f"  Step acceptance: {report['clean_model_steps']}/{report['total_model_steps']} "
            f"({report['step_acceptance_rate'] * 100:.1f}%) | "
            f"Post acceptance: {report['post_acceptance_rate'] * 100:.1f}%"
        )
        click.echo(f"  Scroll summary:  {report['scroll_summary']}")
        click.echo(f"  Anomalies:       {report['anomalies_by_tag']}")
        for u in report["flagged_units"]:
            click.echo(
                f"  [FLAG] step {u['seq']:03d} {u['subtask']:<20} tags={u['anomalies']} "
                f"img={u['image_path']}"
            )
    finally:
        archive.close()


@main.command("compare-branches")
@click.option("--branch-a", required=True, help="Baseline branch (e.g. --mode simple).")
@click.option("--branch-b", required=True, help="Candidate branch (e.g. --mode agent).")
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
def compare_branches_cmd(branch_a: str, branch_b: str, archive_dir: str) -> None:
    """Compare two archived trajectory branches side by side (paired A/B eval)."""
    archive = TrajectoryArchive(archive_dir)
    try:
        report = compare_run_branches(archive, branch_a, branch_b)
        click.echo(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        archive.close()


@main.command("replay-privileged")
@click.option("--branch", required=True, help="Source run branch in TrajectoryArchive.")
@click.option(
    "--seq", required=True, type=int, help="Step seq number from `vii-visual audit`."
)
@click.option("--hint", required=True, help="Minimal generalizing privileged guidance.")
@click.option(
    "--mask-bbox", default="", help="Optional GUI-SD mask bbox x1,y1,x2,y2 (0-1000)."
)
@click.option(
    "--reference-json", default="", help="Optional JSON reference dict for scoring."
)
@click.option("--register", is_flag=True, help="Register example into ValidationStore.")
@click.option(
    "--bucket", default="hard_regression", help="Validation bucket if registering."
)
@click.option(
    "--split",
    type=click.Choice(["eval", "adaptation"]),
    default="eval",
    help="Dataset split ('adaptation' samples are excluded from held-out validation).",
)
@click.option(
    "--rule-id", default="", help="Optional rule provenance ID owning this example."
)
@click.option("--tags", default="", help="Comma-separated failure tags.")
@click.option(
    "--policy-version", default="", help="Policy version (defaults to active)."
)
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
@click.option("--inference-url", default=DEFAULT_INFERENCE_URL)
def replay_privileged_cmd(
    branch: str,
    seq: int,
    hint: str,
    mask_bbox: str,
    reference_json: str,
    register: bool,
    bucket: str,
    split: str,
    rule_id: str,
    tags: str,
    policy_version: str,
    archive_dir: str,
    policy_dir: str,
    inference_url: str,
) -> None:
    """Run a privileged counterfactual replay on one archived step."""
    ref = json.loads(reference_json) if reference_json else None
    bbox = _parse_bbox_opt(mask_bbox)
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]

    async def _run() -> dict[str, Any]:
        archive = TrajectoryArchive(archive_dir)
        registry = PolicyRegistry(policy_dir)
        store = ValidationStore(policy_dir)
        vlm = VlmClient(inference_url)
        try:
            pv = (
                registry.get(policy_version)
                if policy_version
                else registry.get_active()
            )
            return await replay_step_privileged(
                archive,
                vlm,
                branch,
                seq,
                privileged_hint=hint,
                mask_bbox_0_1000=bbox,
                policy=pv,
                store=store if register else None,
                reference=ref,
                register_example=register,
                bucket=bucket,
                split=split,
                rule_id=rule_id,
                failure_tags=tag_list,
            )
        finally:
            archive.close()
            store.close()

    res = asyncio.run(_run())
    click.echo(json.dumps(res, indent=2, ensure_ascii=False))


@main.command("seed-safety")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def seed_safety_cmd(policy_dir: str) -> None:
    """Seed canonical CAPTCHA/login/error/feed safety invariants into ValidationStore."""
    store = ValidationStore(policy_dir)
    try:
        ids = asyncio.run(seed_safety_invariants(store))
        click.echo(json.dumps({"seeded_safety_invariants": ids}, indent=2))
    finally:
        store.close()


@main.command("val-add")
@click.option("--subtask", required=True)
@click.option("--image", "image_path", required=True)
@click.option("--reference-json", required=True, help="JSON reference dict for scorer.")
@click.option("--bucket", default="hard_regression")
@click.option(
    "--split",
    type=click.Choice(["eval", "adaptation"]),
    default="eval",
    help="Dataset split ('adaptation' samples are excluded from held-out validation).",
)
@click.option("--rule-id", default="", help="Optional rule provenance ID.")
@click.option(
    "--crop-bbox", default="", help="Optional crop bbox x1,y1,x2,y2 (for extract_post)."
)
@click.option("--tags", default="")
@click.option("--source-branch", default="")
@click.option("--source-seq", default=0, type=int)
@click.option("--hint", default="", help="Optional verified privileged hint.")
@click.option("--privileged-verified", is_flag=True)
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def val_add_cmd(
    subtask: str,
    image_path: str,
    reference_json: str,
    bucket: str,
    split: str,
    rule_id: str,
    crop_bbox: str,
    tags: str,
    source_branch: str,
    source_seq: int,
    hint: str,
    privileged_verified: bool,
    policy_dir: str,
) -> None:
    """Register or update a curated example in the ValidationStore."""
    store = ValidationStore(policy_dir)
    try:
        ex = store.upsert_example(
            subtask=subtask,
            image_path=image_path,
            reference=json.loads(reference_json),
            bucket=bucket,
            split=split,
            rule_id=rule_id,
            crop_bbox_0_1000=_parse_bbox_opt(crop_bbox),
            failure_tags=[t.strip() for t in tags.split(",") if t.strip()],
            source_branch=source_branch,
            source_seq=source_seq,
            verified_privileged_hint=hint,
            privileged_verified=privileged_verified,
        )
        click.echo(json.dumps(ex.to_dict(), indent=2, ensure_ascii=False))
    finally:
        store.close()


@main.command("val-stats")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
@click.option("--detailed", is_flag=True, help="Include per-example pass rates.")
def val_stats_cmd(policy_dir: str, detailed: bool) -> None:
    """Show ValidationStore bucket stats, per-example pass rates, and OPSD readiness."""
    store = ValidationStore(policy_dir)
    try:
        out: dict[str, Any] = store.stats_summary()
        if detailed:
            out["examples"] = [
                {
                    "example_id": e.example_id,
                    "subtask": e.subtask,
                    "bucket": e.bucket,
                    "tags": e.failure_tags,
                    "times_evaluated": e.times_evaluated,
                    "pass_rate": round(e.pass_rate, 3),
                    "streak": e.consecutive_passes,
                    "last_status": e.last_status,
                    "privileged_verified": e.privileged_verified,
                }
                for e in store.list_examples()
            ]
        click.echo(json.dumps(out, indent=2, ensure_ascii=False))
    finally:
        store.close()


@main.group("policy")
def policy_group() -> None:
    """Manage versioned visual context & LoRA policies."""


@policy_group.command("list")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def policy_list_cmd(policy_dir: str) -> None:
    reg = PolicyRegistry(policy_dir)
    rows = [
        {
            "version_id": v.version_id,
            "parent": v.parent_version_id,
            "kind": v.kind,
            "status": v.status,
            "model_key": v.model_key,
            "adapter_name": v.adapter_name,
            "total_prompt_chars": v.total_prompt_chars(),
            "notes": v.notes,
            "validation": v.validation_summary,
        }
        for v in reg.list_versions()
    ]
    click.echo(json.dumps(rows, indent=2, ensure_ascii=False))


@policy_group.command("show")
@click.option("--version", "version_id", default="", help="Defaults to active version.")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def policy_show_cmd(version_id: str, policy_dir: str) -> None:
    reg = PolicyRegistry(policy_dir)
    pv = reg.get(version_id) if version_id else reg.get_active()
    click.echo(json.dumps(pv.to_dict(), indent=2, ensure_ascii=False))


@policy_group.command("propose-context")
@click.option("--label", required=True, help="Short slug label, e.g. ad_carousel_fix.")
@click.option("--subtask", required=True, help="Subtask name whose prompt is updated.")
@click.option("--prompt", default="", help="New prompt text (or use --prompt-file).")
@click.option(
    "--prompt-file", default="", help="Path to file containing new prompt text."
)
@click.option(
    "--model",
    "model_key",
    default="",
    help="Optional model_key override (e.g. qwen3_vl_4b).",
)
@click.option(
    "--rule-id", default="", help="Optional rule provenance ID for this edit."
)
@click.option(
    "--supersedes-rule-id",
    default="",
    help="Optional older rule_id intentionally superseded by this edit.",
)
@click.option(
    "--chat-uri",
    default="",
    help="Optional anchored chat provenance URI (t3-thread://...#pos=...).",
)
@click.option(
    "--adaptation-sample",
    "adaptation_samples",
    multiple=True,
    help="Trajectory sample URI (vii-traj://...) used to derive this edit (excluded from held-out eval).",
)
@click.option("--notes", default="")
@click.option("--parent", default="", help="Parent version_id (defaults to active).")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def policy_propose_context_cmd(
    label: str,
    subtask: str,
    prompt: str,
    prompt_file: str,
    model_key: str,
    rule_id: str,
    supersedes_rule_id: str,
    chat_uri: str,
    adaptation_samples: tuple[str, ...],
    notes: str,
    parent: str,
    policy_dir: str,
) -> None:
    """Create a candidate ContextVersion (enforces anti-bloat char budget)."""
    text = (
        Path(prompt_file).read_text(encoding="utf-8").strip()
        if prompt_file
        else prompt.strip()
    )
    if not text:
        raise click.UsageError("Provide --prompt or --prompt-file.")
    bindings = []
    if rule_id or supersedes_rule_id or chat_uri or adaptation_samples:
        bindings.append(
            {
                "rule_id": rule_id or label,
                "subtask": subtask,
                "summary": notes,
                "chat_uri": chat_uri,
                "supersedes_rule_id": supersedes_rule_id,
                "adaptation_samples": list(adaptation_samples),
            }
        )
    reg = PolicyRegistry(policy_dir)
    pv = reg.create_candidate(
        label=label,
        kind="context",
        parent_version_id=parent or None,
        model_key=model_key or None,
        subtask_prompt_overrides={subtask: text},
        rule_bindings_append=bindings or None,
        notes=notes,
    )
    click.echo(json.dumps(pv.to_dict(), indent=2, ensure_ascii=False))


@policy_group.command("propose-adapter")
@click.option("--label", required=True)
@click.option(
    "--adapter", "adapter_name", required=True, help="Saved LoRA adapter name on desk."
)
@click.option(
    "--subtask",
    default="",
    help="Optional subtask to bind this LoRA exclusively to (per-task LoRA); omit for policy-wide.",
)
@click.option("--notes", default="")
@click.option("--parent", default="")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def policy_propose_adapter_cmd(
    label: str,
    adapter_name: str,
    subtask: str,
    notes: str,
    parent: str,
    policy_dir: str,
) -> None:
    """Create a candidate AdapterVersion pointing at a trained LoRA adapter (per-subtask or global)."""
    reg = PolicyRegistry(policy_dir)
    pv = reg.create_candidate(
        label=label,
        kind="adapter",
        parent_version_id=parent or None,
        adapter_name=None if subtask else adapter_name,
        subtask_adapter_overrides={subtask: adapter_name} if subtask else None,
        notes=notes,
    )
    click.echo(json.dumps(pv.to_dict(), indent=2, ensure_ascii=False))


@policy_group.command("promote")
@click.option("--version", "version_id", required=True)
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
def policy_promote_cmd(version_id: str, policy_dir: str) -> None:
    reg = PolicyRegistry(policy_dir)
    pv = reg.promote(version_id)
    click.echo(
        json.dumps({"active_version_id": pv.version_id, "status": pv.status}, indent=2)
    )


@main.command("validate")
@click.option(
    "--version",
    "version_id",
    default="",
    help="Candidate version to compare vs active (empty = evaluate active alone).",
)
@click.option(
    "--auto-promote",
    is_flag=True,
    help="Promote candidate if 0 safety regressions and net gain > 0.",
)
@click.option(
    "--full", is_flag=True, help="Evaluate all easy_anchors (disable rotating sample)."
)
@click.option("--anchors-per-subtask", default=3, type=int)
@click.option("--subtasks", default="", help="Optional comma-separated subtask filter.")
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
@click.option("--inference-url", default=DEFAULT_INFERENCE_URL)
@click.option(
    "--unload-after",
    is_flag=True,
    help="Unload the VLM from desk after validation finishes.",
)
def validate_cmd(
    version_id: str,
    auto_promote: bool,
    full: bool,
    anchors_per_subtask: int,
    subtasks: str,
    policy_dir: str,
    inference_url: str,
    unload_after: bool,
) -> None:
    """Run stratified validation (or paired baseline-vs-candidate regression gate) on desk."""
    subtask_list = [s.strip() for s in subtasks.split(",") if s.strip()] or None

    async def _run() -> dict[str, Any]:
        reg = PolicyRegistry(policy_dir)
        store = ValidationStore(policy_dir)
        vlm = VlmClient(inference_url)
        try:
            if not version_id or version_id == reg.get_active().version_id:
                active = reg.get_active()
                exs = store.select_evaluation_slice(
                    seed_key=active.version_id,
                    easy_anchors_per_subtask=anchors_per_subtask,
                    full=full,
                    subtasks=subtask_list,
                )
                rep = await evaluate_policy_on_examples(vlm, active, exs, store=store)
                reg.record_validation(
                    active.version_id,
                    {
                        "pass_rate": rep["pass_rate"],
                        "safety_pass_rate": rep["safety_pass_rate"],
                        "slice_size": rep["total"],
                    },
                )
                return rep
            return await validate_and_maybe_promote(
                vlm,
                reg,
                store,
                version_id,
                auto_promote=auto_promote,
                full=full,
                easy_anchors_per_subtask=anchors_per_subtask,
                subtasks=subtask_list,
            )
        finally:
            store.close()
            if unload_after:
                try:
                    await vlm.unload_model()
                except Exception as exc:  # noqa: BLE001
                    log.warning("Failed to unload model after validation: %s", exc)

    res = asyncio.run(_run())
    click.echo(json.dumps(res, indent=2, ensure_ascii=False))


@main.command("serve-inspector")
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=8765, type=int)
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
def serve_inspector(host: str, port: int, archive_dir: str) -> None:
    """Run the standalone Agent Vision web dashboard."""
    click.echo(f"Serving Vii Agent Vision on http://{host}:{port}")
    run_inspector_server(host=host, port=port, archive_dir=archive_dir)


@main.command("login")
@click.option(
    "--url", default="https://www.reddit.com", help="Site URL to open for manual login."
)
def login_browser(url: str) -> None:
    """Open the persistent Vii Visual Browser window so you can log in and save cookies."""
    from PySide6.QtCore import QUrl

    driver = QtWebEngineVisualDriver(
        visible=True, window_title="Vii Visual Browser — Log In & Close Window"
    )
    driver._view.setUrl(QUrl(url))
    click.echo(
        f"Opened {url} in persistent profile ({driver._profile_dir}). Log in, then close the browser window."
    )
    driver._app.exec()


@main.command("run-feed")
@click.option("--url", required=True, help="Feed URL (http(s):// or file://).")
@click.option("--platform", default="social")
@click.option("--source-name", default="feed")
@click.option("--max-posts", default=5, type=int)
@click.option("--max-steps", default=16, type=int)
@click.option(
    "--mode",
    type=click.Choice(["simple", "agent"]),
    default="simple",
    help="Pipeline mode: 'simple' (Row A default) or 'agent' (Row B 1-frame VLM planner).",
)
@click.option(
    "--model", "model_key", default="", help="Override active policy model_key."
)
@click.option(
    "--policy-version", default="", help="Policy version ID (defaults to active)."
)
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
@click.option("--inference-url", default=DEFAULT_INFERENCE_URL)
@click.option(
    "--visible/--headless", default=True, help="Show interactive browser window."
)
@click.option(
    "--interactive/--no-interactive",
    default=True,
    help="Wait for human resume on CAPTCHA/login.",
)
@click.option(
    "--wait-login",
    is_flag=True,
    help="Pause right after opening URL so you can log in first, then click Resume in Agent Vision.",
)
@click.option(
    "--inspector-port",
    default=8765,
    type=int,
    help="Live Agent Vision port (0 to disable).",
)
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
@click.option("--out-dir", default="/tmp/vii_visual_out")
@click.option(
    "--push-curator", default="", help="Curator feed name to push extracted posts to."
)
@click.option(
    "--supervise",
    type=click.Choice(["off", "on-anomaly", "sample"]),
    default="off",
    help="Live blocking supervision gate mode.",
)
@click.option("--supervise-rate", default=0.25, type=float)
@click.option("--supervise-timeout", default=120.0, type=float)
@click.option(
    "--unload-after",
    is_flag=True,
    help="Unload the VLM from desk after run finishes so GPU VRAM is freed.",
)
def run_feed(
    url: str,
    platform: str,
    source_name: str,
    max_posts: int,
    max_steps: int,
    mode: str,
    model_key: str,
    policy_version: str,
    policy_dir: str,
    inference_url: str,
    visible: bool,
    interactive: bool,
    wait_login: bool,
    inspector_port: int,
    archive_dir: str,
    out_dir: str,
    push_curator: str,
    supervise: str,
    supervise_rate: float,
    supervise_timeout: float,
    unload_after: bool,
) -> None:
    """Run the visual-only FeedGatherWorkflow."""
    if not visible:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    async def _run() -> None:
        reg = PolicyRegistry(policy_dir)
        policy = reg.get(policy_version) if policy_version else reg.get_active()
        effective_model = model_key or policy.model_key

        vlm = VlmClient(inference_url)
        st = (await vlm.status()).get("model", {})
        if st.get("state") != "loaded" or st.get("model_key") != effective_model:
            click.echo(f"Loading model {effective_model} on {inference_url} ...")
            await vlm.load_model(effective_model, wait=True)
        if policy.adapter_name and st.get("adapter") != policy.adapter_name:
            click.echo(
                f"Loading LoRA adapter {policy.adapter_name} on {inference_url} ..."
            )
            await vlm.load_adapter(policy.adapter_name)

        archive = TrajectoryArchive(archive_dir)
        bridge = CuratorBridge(
            out_dir,
            feed_name=push_curator or None,
            push_enabled=bool(push_curator),
        )
        vision_state = AgentVisionState()
        vision_state.bind_loop(asyncio.get_running_loop())

        if inspector_port > 0:
            bound_port = _pick_available_port("127.0.0.1", inspector_port)
            if bound_port is None:
                click.echo(
                    f"WARNING: Inspector port {inspector_port} (and fallbacks) already in use; "
                    "continuing without live Agent Vision server.",
                    err=True,
                )
            else:
                if bound_port != inspector_port:
                    click.echo(
                        f"WARNING: Inspector port {inspector_port} is already in use; "
                        f"binding live Agent Vision to http://127.0.0.1:{bound_port} instead.",
                        err=True,
                    )
                app = create_inspector_app(vision_state, archive=archive)
                server = uvicorn.Server(
                    uvicorn.Config(
                        app, host="127.0.0.1", port=bound_port, log_level="warning"
                    )
                )
                t = threading.Thread(target=server.run, daemon=True)
                t.start()
                click.echo(f"Agent Vision live at http://127.0.0.1:{bound_port}")

        driver = QtWebEngineVisualDriver(visible=visible)
        driver.start_event_pump()
        try:
            if wait_login:
                from assistant.visual.models import PageState, PageStateAssessment

                await driver.open_url(url)
                vision_state.raise_human_alert(
                    PageStateAssessment(
                        state=PageState.LOGIN_REQUIRED,
                        confidence=1.0,
                        reason="Waiting for manual login — log in inside the browser window, then click Resume in Agent Vision.",
                    )
                )
                click.echo(
                    f"Paused for manual login. Log in inside the browser window, then click 'Resume' at http://127.0.0.1:{inspector_port}"
                )
                await vision_state.resume_event.wait()

            gate = LiveSupervisionGate(
                mode=supervise,
                sample_rate=supervise_rate,
                timeout_s=supervise_timeout,
                vision_state=vision_state,
            )
            runner = VisualWorkflowRunner(
                surface=driver,
                vlm=vlm,
                archive=archive,
                bridge=bridge,
                vision_state=vision_state,
                model_key=effective_model,
                policy=policy,
                supervision_gate=gate,
                interactive_human_resume=interactive,
            )
            res = await runner.run_feed_gather(
                url=url,
                platform=platform,
                source_name=source_name,
                target_posts=max_posts,
                max_steps=max_steps,
                mode=mode,
            )
            summary = res.summary_dict()
            summary["mode"] = mode
            summary["policy_version"] = policy.version_id
            summary["adapter_name"] = policy.adapter_name
            if push_curator:
                summary["curator_outbox_flush"] = await bridge.flush_outbox()
            click.echo(json.dumps(summary, indent=2))
        finally:
            await driver.close()
            archive.close()
            if unload_after:
                try:
                    await vlm.unload_model()
                except Exception as exc:  # noqa: BLE001
                    log.warning("Failed to unload model after run: %s", exc)

    asyncio.run(_run())


@main.command("flush-curator")
@click.option("--out-dir", default="/tmp/vii_visual_out")
def flush_curator(out_dir: str) -> None:
    """Flush queued visual posts from the local Curator outbox once Curator is running."""
    bridge = CuratorBridge(out_dir, push_enabled=True)
    res = asyncio.run(bridge.flush_outbox())
    click.echo(json.dumps(res, indent=2))


@main.command("export-distill")
@click.option("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR))
@click.option("--policy-dir", default=str(DEFAULT_POLICY_DIR))
@click.option(
    "--verified-only",
    is_flag=True,
    help="Export privileged-verified examples from ValidationStore.",
)
@click.option("--out", "out_jsonl", required=True)
def export_distill(
    archive_dir: str, policy_dir: str, verified_only: bool, out_jsonl: str
) -> None:
    """Export reviewed or privileged-verified samples to OPSD self-distillation JSONL."""
    if verified_only:
        reg = PolicyRegistry(policy_dir)
        store = ValidationStore(policy_dir)
        try:
            n = store.export_verified_distillation_jsonl(
                out_jsonl, policy=reg.get_active()
            )
            click.echo(f"Exported {n} privileged-verified samples to {out_jsonl}")
        finally:
            store.close()
        return

    archive = TrajectoryArchive(archive_dir)
    try:
        n = archive.export_distillation_samples(out_jsonl)
        click.echo(f"Exported {n} reviewed samples to {out_jsonl}")
    finally:
        archive.close()


@main.command("verify-branch")
@click.option("--branch", required=True, help="Recorded SivKit trajectory branch name.")
@click.option("--inference-url", default=DEFAULT_INFERENCE_URL)
@click.option(
    "--max-posts", type=int, default=0, help="Limit posts verified (0 = all)."
)
@click.option(
    "--no-kv-cache",
    is_flag=True,
    default=False,
    help="Disable per-crop KV prefix checkpoint reuse on desk.",
)
@click.option(
    "--unload-after",
    is_flag=True,
    default=False,
    help="Unload the VLM from desk cleanly after verification completes.",
)
@click.option(
    "--json-out",
    default="",
    help="Optional path to write full JSON verification report.",
)
@click.option(
    "--html-out",
    default="",
    help="Optional path to write self-contained visual HTML mistake report.",
)
def verify_branch_cmd(
    branch: str,
    inference_url: str,
    max_posts: int,
    no_kv_cache: bool,
    unload_after: bool,
    json_out: str,
    html_out: str,
) -> None:
    """Run atomic VLM verification subtasks (header, ad cues, fidelity) over a recorded branch."""
    from assistant.visual.verifier import render_verification_report_html, verify_branch

    archive = TrajectoryArchive()
    vlm = VlmClient(inference_url)

    async def _run() -> dict[str, Any]:
        try:
            return await verify_branch(
                archive,
                vlm,
                branch,
                max_posts=max_posts or None,
                use_kv_checkpoints=not no_kv_cache,
                include_thumbnails=True,
            )
        finally:
            if unload_after:
                try:
                    await vlm.unload_model()
                except Exception as exc:  # noqa: BLE001
                    log.warning("Failed to unload model after verify-branch: %s", exc)

    try:
        report = asyncio.run(_run())
    finally:
        archive.close()

    if html_out:
        out_p = Path(html_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_verification_report_html(report), encoding="utf-8")

    # Strip large base64 thumbnails from stdout summary unless writing JSON file
    if json_out:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary = {k: v for k, v in report.items() if k != "results"}
    summary["flagged_seqs"] = [
        {
            "seq": r["seq"],
            "mistakes": r["mistakes"],
            "caught_silently": r["caught_silently"],
            "title": (r.get("extracted") or {}).get("title", "")[:60],
        }
        for r in (report.get("results") or [])
        if r.get("mistakes") or r.get("heuristic_anomalies")
    ]
    if html_out:
        summary["html_report"] = str(Path(html_out).resolve())
    click.echo(json.dumps(summary, indent=2, ensure_ascii=False))


@main.command("add-review")
@click.argument("branch")
@click.option("--title", required=True, help="Short heading for the supervisor review.")
@click.option(
    "--author",
    default="supervisor",
    help="Author label (supervisor | manager | human).",
)
@click.option(
    "--tags",
    default="",
    help="Comma-separated tags (e.g. clipped-top,ad-cues).",
)
@click.option("--body", default="", help="Inline Markdown review body.")
@click.option(
    "--file",
    "body_file",
    default="",
    help="Path to a Markdown file to import as the review body.",
)
@click.option("--review-id", default="", help="Optional existing review ID to update.")
def add_review_cmd(
    branch: str,
    title: str,
    author: str,
    tags: str,
    body: str,
    body_file: str,
    review_id: str,
) -> None:
    """Attach a free-form Markdown supervisor review (with [[seq:N]] / vii-traj:// refs) to a branch."""
    from assistant.visual.analysis_store import AnalysisStore

    text = body
    if body_file:
        text = Path(body_file).read_text(encoding="utf-8")
    if not text.strip():
        raise click.UsageError("Provide --body or --file with non-empty Markdown.")

    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    store = AnalysisStore()
    saved = store.save_review(
        branch,
        title=title,
        body=text,
        author=author,
        tags=tag_list,
        review_id=review_id or None,
    )
    click.echo(json.dumps(saved, indent=2, ensure_ascii=False))


@main.command("calibrate")
@click.option(
    "--models",
    default="gui_owl_1_5_4b,qwen3_vl_4b,qwen3_5_4b",
    help="Comma-separated model keys to benchmark on desk.",
)
@click.option("--inference-url", default=DEFAULT_INFERENCE_URL)
@click.option("--out-json", default="/tmp/vii_calibration_report.json")
def calibrate(models: str, inference_url: str, out_json: str) -> None:
    """Run the offline objective visual calibration suite across candidate VLMs."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from assistant.visual.eval_suite import run_calibration_benchmark

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    report = asyncio.run(
        run_calibration_benchmark(
            model_keys=model_list,
            inference_url=inference_url,
            out_json=Path(out_json),
        )
    )
    click.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

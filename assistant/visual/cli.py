"""CLI entrypoint (``vii-visual``) for running visual workflows, calibration, and Agent Vision."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from pathlib import Path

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
from assistant.visual.vlm_client import DEFAULT_INFERENCE_URL, VlmClient
from assistant.visual.workflow import VisualWorkflowRunner

log = logging.getLogger(__name__)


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
@click.option("--model", "model_key", default="gui_owl_1_5_4b")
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
def run_feed(
    url: str,
    platform: str,
    source_name: str,
    max_posts: int,
    max_steps: int,
    model_key: str,
    inference_url: str,
    visible: bool,
    interactive: bool,
    wait_login: bool,
    inspector_port: int,
    archive_dir: str,
    out_dir: str,
    push_curator: str,
) -> None:
    """Run the visual-only FeedGatherWorkflow."""
    if not visible:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    async def _run() -> None:
        vlm = VlmClient(inference_url)
        st = (await vlm.status()).get("model", {})
        if st.get("state") != "loaded" or st.get("model_key") != model_key:
            click.echo(f"Loading model {model_key} on {inference_url} ...")
            await vlm.load_model(model_key, wait=True)

        archive = TrajectoryArchive(archive_dir)
        bridge = CuratorBridge(
            out_dir,
            feed_name=push_curator or None,
            push_enabled=bool(push_curator),
        )
        vision_state = AgentVisionState()
        vision_state.bind_loop(asyncio.get_running_loop())

        if inspector_port > 0:
            app = create_inspector_app(vision_state, archive=archive)
            server = uvicorn.Server(
                uvicorn.Config(
                    app, host="127.0.0.1", port=inspector_port, log_level="warning"
                )
            )
            t = threading.Thread(target=server.run, daemon=True)
            t.start()
            click.echo(f"Agent Vision live at http://127.0.0.1:{inspector_port}")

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

            runner = VisualWorkflowRunner(
                surface=driver,
                vlm=vlm,
                archive=archive,
                bridge=bridge,
                vision_state=vision_state,
                model_key=model_key,
                interactive_human_resume=interactive,
            )
            res = await runner.run_feed_gather(
                url=url,
                platform=platform,
                source_name=source_name,
                target_posts=max_posts,
                max_steps=max_steps,
            )
            summary = res.summary_dict()
            if push_curator:
                summary["curator_outbox_flush"] = await bridge.flush_outbox()
            click.echo(json.dumps(summary, indent=2))
        finally:
            await driver.close()
            archive.close()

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
@click.option("--out", "out_jsonl", required=True)
def export_distill(archive_dir: str, out_jsonl: str) -> None:
    """Export reviewed trajectory steps to self-distillation JSONL."""
    archive = TrajectoryArchive(archive_dir)
    try:
        n = archive.export_distillation_samples(out_jsonl)
        click.echo(f"Exported {n} reviewed samples to {out_jsonl}")
    finally:
        archive.close()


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

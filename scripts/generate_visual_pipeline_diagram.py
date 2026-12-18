#!/usr/bin/env python3
"""Generate a clean, minimal, linear left-to-right .drawio flowchart comparing
Vii Visual's Current Pipeline against the Conservative VLM-Steered Pipeline.

Usage:
    /sync/projects/misli/dev_venv/bin/python scripts/generate_visual_pipeline_diagram.py
    python3 /sync/projects/misli/triage-tree/scripts/drawio_server.py docs/visual-pipeline.drawio --port 8788
"""

from __future__ import annotations

import argparse
import html
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "docs" / "visual-pipeline.drawio"


# Restrained, low-noise palette on crisp white cards:
#   programmatic (code / qt / cv): neutral slate border
#   local vlm:                     clean indigo border
#   supervisor:                    dashed charcoal border
#   turned_vlm (the ONLY highlight): warm amber border & subtle tint
KINDS: dict[str, dict[str, str]] = {
    "code": {
        "fill": "#ffffff",
        "stroke": "#cbd5e1",
        "stroke_w": "1.5",
        "dashed": "0",
        "tag_bg": "#f1f5f9",
        "tag_fg": "#475569",
    },
    "vlm": {
        "fill": "#ffffff",
        "stroke": "#4f46e5",
        "stroke_w": "2",
        "dashed": "0",
        "tag_bg": "#eef2ff",
        "tag_fg": "#3730a3",
    },
    "supervisor": {
        "fill": "#ffffff",
        "stroke": "#64748b",
        "stroke_w": "1.5",
        "dashed": "1",
        "tag_bg": "#f1f5f9",
        "tag_fg": "#334155",
    },
    "turned_vlm": {
        "fill": "#fffbeb",
        "stroke": "#d97706",
        "stroke_w": "2.5",
        "dashed": "0",
        "tag_bg": "#fef3c7",
        "tag_fg": "#92400e",
    },
}


@dataclass(frozen=True)
class Node:
    id: str
    col: int  # 0..11
    row: int  # 0 = Current, 1 = Proposed
    title: str
    tag: str
    detail: str
    kind: str  # code | vlm | supervisor | turned_vlm
    changed_badge: str = ""


def _add_vertex(
    root: ET.Element,
    *,
    cell_id: str,
    value: str,
    style: str,
    x: int,
    y: int,
    w: int,
    h: int,
) -> None:
    cell = ET.SubElement(
        root,
        "mxCell",
        id=cell_id,
        parent="1",
        value=value,
        style=style,
        vertex="1",
    )
    ET.SubElement(
        cell,
        "mxGeometry",
        x=str(x),
        y=str(y),
        width=str(w),
        height=str(h),
        **{"as": "geometry"},
    )


def _add_edge(
    root: ET.Element,
    *,
    edge_id: str,
    source: str,
    target: str,
    label: str = "",
    color: str = "#64748b",
    dashed: bool = False,
    stroke_w: float = 1.6,
    exit_x: float | None = None,
    exit_y: float | None = None,
    entry_x: float | None = None,
    entry_y: float | None = None,
    waypoints: tuple[tuple[int, int], ...] = (),
    label_y: int = 0,
    bidirectional: bool = False,
) -> None:
    parts = [
        "edgeStyle=orthogonalEdgeStyle",
        "rounded=1",
        "orthogonalLoop=1",
        "jettySize=auto",
        "html=1",
        f"strokeColor={color}",
        f"strokeWidth={stroke_w}",
        "endArrow=block",
        "endFill=1",
        "fontSize=11",
        "fontColor=#475569",
        "labelBackgroundColor=#ffffff",
    ]
    if bidirectional:
        parts.extend(["startArrow=block", "startFill=1"])
    if dashed:
        parts.append("dashed=1")
        parts.append("dashPattern=6 5")
    if exit_x is not None:
        parts.append(f"exitX={exit_x}")
    if exit_y is not None:
        parts.append(f"exitY={exit_y}")
    if entry_x is not None:
        parts.append(f"entryX={entry_x}")
    if entry_y is not None:
        parts.append(f"entryY={entry_y}")
    if exit_x is not None or exit_y is not None:
        parts.append("exitDx=0;exitDy=0")
    if entry_x is not None or entry_y is not None:
        parts.append("entryDx=0;entryDy=0")

    cell = ET.SubElement(
        root,
        "mxCell",
        id=edge_id,
        parent="1",
        value=html.escape(label),
        style=";".join(parts) + ";",
        edge="1",
        source=source,
        target=target,
    )
    attrs: dict[str, str] = {"relative": "1", "as": "geometry"}
    if label_y != 0:
        attrs["y"] = str(label_y)
    geom = ET.SubElement(cell, "mxGeometry", **attrs)
    if waypoints:
        arr = ET.SubElement(geom, "Array", **{"as": "points"})
        for wx, wy in waypoints:
            ET.SubElement(arr, "mxPoint", x=str(wx), y=str(wy))


def build_diagram() -> ET.ElementTree:
    mxfile = ET.Element(
        "mxfile",
        host="vii-assistant-diagram-generator",
        modified="2026-12-18T10:15:00.000Z",
        agent="generate_visual_pipeline_diagram.py",
        version="24.0.0",
        type="device",
    )
    diagram = ET.SubElement(
        mxfile,
        "diagram",
        id="vii-visual-linear-pipelines",
        name="Linear Pipeline Comparison",
    )

    # Generous infinite-canvas linear geometry
    node_w = 244
    node_h = 120
    col_gap = 88
    col_step = node_w + col_gap  # 332px per stage
    left_x = 110
    row_a_y = 224
    row_b_y = 610
    total_cols = 12
    canvas_w = left_x + total_cols * col_step + 60
    canvas_h = 955

    graph = ET.SubElement(
        diagram,
        "mxGraphModel",
        dx="1800",
        dy="900",
        grid="1",
        gridSize="10",
        guides="1",
        tooltips="1",
        connect="1",
        arrows="1",
        fold="1",
        page="0",
        pageScale="1",
        pageWidth=str(canvas_w),
        pageHeight=str(canvas_h),
        math="0",
        shadow="0",
        background="#ffffff",
    )
    root = ET.SubElement(graph, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    # ── Minimal Header & Legend (top-left, calm typography) ──────────────────
    header_html = (
        "<div style='line-height:1.6;'>"
        "<span style='font-size:18px;color:#0f172a;'><b>Vii Visual Pipeline — Current vs. Conservative VLM-Steered Flow</b></span><br/>"
        "<span style='font-size:12px;color:#64748b;'>"
        "<span style='border:1.5px solid #cbd5e1;background:#ffffff;color:#475569;padding:2px 8px;border-radius:4px;'>Programmatic (Code / Qt / CV)</span> &nbsp;&nbsp;"
        "<span style='border:2px solid #4f46e5;background:#ffffff;color:#3730a3;padding:2px 8px;border-radius:4px;font-weight:600;'>Local VLM (desk)</span> &nbsp;&nbsp;"
        "<span style='border:1.5px dashed #64748b;background:#ffffff;color:#334155;padding:2px 8px;border-radius:4px;'>Cloud Supervisor (Copilot Neon)</span> &nbsp;&nbsp;"
        "<span style='border:2.5px solid #d97706;background:#fffbeb;color:#92400e;padding:2px 8px;border-radius:4px;font-weight:700;'>★ Turned to VLM (New)</span>"
        "</span>"
        "</div>"
    )
    _add_vertex(
        root,
        cell_id="title_block",
        value=header_html,
        style="text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;strokeColor=none;fillColor=none;",
        x=left_x,
        y=34,
        w=1400,
        h=64,
    )

    # ── Quiet Row Lane Labels (no heavy boxes, just clean horizontal rails) ──
    _add_vertex(
        root,
        cell_id="lane_a_label",
        value=(
            "<span style='font-size:13px;color:#0f172a;'><b>A. Current Pipeline</b></span>"
            " &nbsp;<span style='font-size:12px;color:#64748b;'>— Stateless VLM steps + deterministic Python framing (<code>--mode simple</code>)</span>"
        ),
        style="text;html=1;align=left;verticalAlign=middle;whiteSpace=wrap;strokeColor=none;fillColor=none;",
        x=left_x,
        y=row_a_y - 72,
        w=1100,
        h=26,
    )
    _add_vertex(
        root,
        cell_id="lane_b_label",
        value=(
            "<span style='font-size:13px;color:#92400e;'><b>B. Conservative VLM-Steered Pipeline</b></span>"
            " &nbsp;<span style='font-size:12px;color:#64748b;'>— 1-frame KV + ~150-token text memory (<code>--mode agent</code>)</span>"
        ),
        style="text;html=1;align=left;verticalAlign=middle;whiteSpace=wrap;strokeColor=none;fillColor=none;",
        x=left_x,
        y=458,
        w=920,
        h=26,
    )

    # Subtle horizontal separator line between Row A and Row B
    sep_y = 430
    _add_vertex(
        root,
        cell_id="lane_divider",
        value="",
        style="line;strokeWidth=1;strokeColor=#e2e8f0;dashed=1;dashPattern=8 6;fillColor=none;",
        x=left_x,
        y=sep_y,
        w=total_cols * col_step - col_gap,
        h=10,
    )

    # Subtle vertical phase markers across the top of Row A
    phases = [
        ("ph_setup", "STARTUP", 0, 2),
        ("ph_frame", "PER-FRAME LOOP (1 VIEWPORT AT A TIME)", 2, 11),
        ("ph_post", "POST-RUN", 11, 12),
    ]
    for pid, plabel, c_start, c_end in phases:
        px = left_x + c_start * col_step
        pw = (c_end - c_start) * col_step - col_gap
        _add_vertex(
            root,
            cell_id=pid,
            value=f"<span style='font-size:10px;letter-spacing:0.8px;color:#94a3b8;font-weight:700;'>{plabel}</span>",
            style=(
                "text;html=1;align=left;verticalAlign=bottom;whiteSpace=wrap;"
                "strokeColor=none;fillColor=none;spacingBottom=4;"
            ),
            x=px,
            y=116,
            w=pw,
            h=22,
        )

    # ── Nodes (12 aligned columns × 2 rows) ──────────────────────────────────
    nodes = [
        # Row A — Current Pipeline
        Node(
            "a0",
            0,
            0,
            "1. Scheduled Run",
            "SUPERVISOR",
            "07:00 / 11:00 / 19:00\nReads playbook, launches CLI",
            "supervisor",
        ),
        Node(
            "a1",
            1,
            0,
            "2. Load Policy & VCS",
            "CODE",
            "Active PolicyVersion (v0004)\ngui_owl_1_5_4b + SivKit run/*",
            "code",
        ),
        Node(
            "a2",
            2,
            0,
            "3. Open & Capture",
            "QT / OS",
            "QtWebEngine cookies, settle\ngrab() PNG + blank guard",
            "code",
        ),
        Node(
            "a3",
            3,
            0,
            "4. KV Prefix + Gate",
            "LOCAL VLM + CODE",
            "assess_page_state (KV cached)\nFail-closed captcha/login stop",
            "vlm",
        ),
        Node(
            "a4",
            4,
            0,
            "5. Detect Posts",
            "LOCAL VLM",
            "detect_visible_posts (KV hit)\nCard bboxes + clipped_* tags",
            "vlm",
        ),
        Node(
            "a5",
            5,
            0,
            "6. Framing Rules",
            "CODE",
            "Hardcoded clipped_top/bottom\nModal Escape + desired_px",
            "code",
        ),
        Node(
            "a6",
            6,
            0,
            "7. Crop Post",
            "CV / PIL",
            "PIL crop card bbox\nDownscale ≤ 1024px",
            "code",
        ),
        Node(
            "a7",
            7,
            0,
            "8. Extract Post",
            "LOCAL VLM",
            "Focused OCR + is_ad, votes,\ntimestamp_text, title_bbox",
            "vlm",
        ),
        Node(
            "a8",
            8,
            0,
            "9. Media & Link",
            "CV / PIL + QT",
            "PIL inner media crops\nNative linkHovered URL",
            "code",
        ),
        Node(
            "a9",
            9,
            0,
            "10. Parse & Push",
            "CODE",
            "post_id, posted_at, Jaccard\nSivKit + Curator / outbox",
            "code",
        ),
        Node(
            "a10",
            10,
            0,
            "11. Scroll & Odometry",
            "QT + CV",
            "px_per_unit wheel (≤ 45%)\nOpenCV 4-band dy_px + EMA",
            "code",
        ),
        Node(
            "a11",
            11,
            0,
            "12. Audit & Distill",
            "SUPERVISOR + VLM",
            "Audit → replay-privileged\nValidationStore 4-bucket gate",
            "supervisor",
        ),
        # Row B — Proposed Conservative VLM-Steered Pipeline
        Node(
            "b0",
            0,
            1,
            "1. Scheduled Run",
            "SUPERVISOR",
            "07:00 / 11:00 / 19:00\nLaunches CLI (--mode agent)",
            "supervisor",
        ),
        Node(
            "b1",
            1,
            1,
            "2. Policy + Generalist Base",
            "CODE + VLM SWAP",
            "Active PolicyVersion + SivKit run/*\nSwaps model -> Qwen3-VL-4B (bf16)",
            "turned_vlm",
            "★ MODEL",
        ),
        Node(
            "b2",
            2,
            1,
            "3. Open & Capture",
            "QT / OS",
            "QtWebEngine cookies, settle\ngrab() PNG + blank guard",
            "code",
        ),
        Node(
            "b3",
            3,
            1,
            "4. KV Prefix + Gate",
            "LOCAL VLM + CODE",
            "assess_page_state (KV cached)\nFail-closed captcha/login stop",
            "vlm",
        ),
        Node(
            "b4",
            4,
            1,
            "5. Compact Memory",
            "CODE",
            "~150 tok text state: goal,\nlast 5 titles, last scroll dy_px",
            "code",
        ),
        Node(
            "b5",
            5,
            1,
            "6. VLM Frame Planner",
            "LOCAL VLM",
            "Emits extract / scroll(dir, frac)\n/ click / press_key / done",
            "turned_vlm",
            "★ PHASE A",
        ),
        Node(
            "b6",
            6,
            1,
            "7. Crop Post",
            "CV / PIL",
            "PIL crop card bbox\nDownscale ≤ 1024px",
            "code",
        ),
        Node(
            "b7",
            7,
            1,
            "8. Extract Post",
            "LOCAL VLM",
            "Focused OCR + is_ad, votes,\ntimestamp_text, title_bbox",
            "vlm",
        ),
        Node(
            "b8",
            8,
            1,
            "9. Media & Link",
            "CV / PIL + QT",
            "PIL inner media crops\nNative linkHovered URL",
            "code",
        ),
        Node(
            "b9",
            9,
            1,
            "10. Semantic Dedup & Push",
            "LOCAL VLM + CODE",
            "Keeps & marks ads (is_ad)\nDedup via memory + post_id → Curator",
            "turned_vlm",
            "★ PHASE B",
        ),
        Node(
            "b10",
            10,
            1,
            "11. Motor & Odometry",
            "QT + CV",
            "Executes VLM scroll(dir, frac)\nFeeds dy_px text → Step 5",
            "code",
        ),
        Node(
            "b11",
            11,
            1,
            "12. Audit & Distill (+Steering)",
            "SUPERVISOR + VLM",
            "Same 4-bucket gate + now replays\nStep 6 steering & A/B vs Row A",
            "supervisor",
        ),
    ]

    for n in nodes:
        x = left_x + n.col * col_step
        y = row_a_y if n.row == 0 else row_b_y
        st = KINDS[n.kind]
        badge_extra = (
            f" &nbsp;<span style='background:#d97706;color:#ffffff;font-size:9px;"
            f"padding:1px 5px;border-radius:3px;font-weight:700;'>{html.escape(n.changed_badge)}</span>"
            if n.changed_badge
            else ""
        )
        detail_html = "<br/>".join(html.escape(line) for line in n.detail.splitlines())
        val = (
            f"<div style='text-align:left;line-height:1.42;'>"
            f"<span style='font-size:13px;color:#0f172a;'><b>{html.escape(n.title)}</b></span><br/>"
            f"<span style='background:{st['tag_bg']};color:{st['tag_fg']};font-size:10px;"
            f"padding:1px 6px;border-radius:3px;font-weight:600;'>{html.escape(n.tag)}</span>{badge_extra}"
            f"<div style='margin-top:7px;font-size:11.5px;color:#475569;'>{detail_html}</div>"
            f"</div>"
        )
        dash = "dashed=1;dashPattern=6 4;" if st["dashed"] == "1" else ""
        style = (
            f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;align=left;verticalAlign=top;"
            f"spacingLeft=12;spacingRight=10;spacingTop=10;spacingBottom=8;"
            f"fillColor={st['fill']};strokeColor={st['stroke']};strokeWidth={st['stroke_w']};"
            f"fontFamily=Helvetica;{dash}"
        )
        _add_vertex(
            root, cell_id=n.id, value=val, style=style, x=x, y=y, w=node_w, h=node_h
        )

    # ── Linear Left-to-Right Arrows (Row A & Row B) ──────────────────────────
    for i in range(total_cols - 1):
        a_label = "done" if i == 10 else ""
        if i == 5:
            b_label = "extract(bbox)"
        elif i == 10:
            b_label = "done"
        else:
            b_label = ""
        _add_edge(
            root,
            edge_id=f"ea_{i}",
            source=f"a{i}",
            target=f"a{i+1}",
            label=a_label,
            color="#64748b",
            exit_x=1.0,
            exit_y=0.5,
            entry_x=0.0,
            entry_y=0.5,
            label_y=-14 if a_label else 0,
        )
        b_color = "#d97706" if i in (4, 5, 8, 9) else "#64748b"
        _add_edge(
            root,
            edge_id=f"eb_{i}",
            source=f"b{i}",
            target=f"b{i+1}",
            label=b_label,
            color=b_color,
            exit_x=1.0,
            exit_y=0.5,
            entry_x=0.0,
            entry_y=0.5,
            label_y=-14 if b_label else 0,
        )

    # Helper for column X coordinates
    def col_x(c: int, frac: float = 0.5) -> int:
        return left_x + c * col_step + int(round(node_w * frac))

    # ── Top Clarification Arcs (KV reuse + VLM action routing) ───────────────
    # Row A: Step 4 KV cache reused by Step 5
    _add_edge(
        root,
        edge_id="kv_reuse_a",
        source="a3",
        target="a4",
        label="reuses image KV",
        color="#4f46e5",
        dashed=True,
        stroke_w=1.4,
        exit_x=0.5,
        exit_y=0.0,
        entry_x=0.5,
        entry_y=0.0,
        waypoints=((col_x(3, 0.5), row_a_y - 26), (col_x(4, 0.5), row_a_y - 26)),
    )
    # Row B: Step 4 1-frame KV cache jumps over Step 5 (text memory) into Step 6 (VLM Frame Planner)
    _add_edge(
        root,
        edge_id="kv_reuse_b",
        source="b3",
        target="b5",
        label="reuses 1-frame image KV",
        color="#4f46e5",
        dashed=True,
        stroke_w=1.4,
        exit_x=0.5,
        exit_y=0.0,
        entry_x=0.14,
        entry_y=0.0,
        waypoints=((col_x(3, 0.5), row_b_y - 36), (col_x(5, 0.14), row_b_y - 36)),
    )
    # Row B: Step 6 (VLM Frame Planner) non-extract actions skip Crop/OCR straight to Step 11 (Motor)
    _add_edge(
        root,
        edge_id="planner_motor_bypass",
        source="b5",
        target="b10",
        label="scroll(dir, frac) / click / press_key  (skips crop & OCR)",
        color="#d97706",
        dashed=True,
        stroke_w=1.6,
        exit_x=0.86,
        exit_y=0.0,
        entry_x=0.5,
        entry_y=0.0,
        waypoints=((col_x(5, 0.86), row_b_y - 36), (col_x(10, 0.5), row_b_y - 36)),
    )

    # ── Clean Frame Loopback & Memory Feedback Arcs (below each lane) ────────
    _add_edge(
        root,
        edge_id="loop_a",
        source="a10",
        target="a2",
        label="next frame (until target_posts / end_of_feed)",
        color="#64748b",
        dashed=True,
        exit_x=0.5,
        exit_y=1.0,
        entry_x=0.5,
        entry_y=1.0,
        waypoints=(
            (col_x(10, 0.5), row_a_y + node_h + 44),
            (col_x(2, 0.5), row_a_y + node_h + 44),
        ),
    )
    # Row B inner feedback loop: Step 10 + 11 state updates feed Step 5 (Compact Memory)
    _add_edge(
        root,
        edge_id="mem_feedback_b",
        source="b10",
        target="b4",
        label="updates memory (last 5 titles + scroll dy_px)",
        color="#64748b",
        dashed=True,
        stroke_w=1.4,
        exit_x=0.35,
        exit_y=1.0,
        entry_x=0.5,
        entry_y=1.0,
        waypoints=(
            (col_x(10, 0.35), row_b_y + node_h + 36),
            (col_x(4, 0.5), row_b_y + node_h + 36),
        ),
    )
    # Row B outer frame loop: Step 11 -> Step 3 (capture next frame)
    _add_edge(
        root,
        edge_id="loop_b",
        source="b10",
        target="b2",
        label="next frame (until VLM emits done / target_posts)",
        color="#d97706",
        dashed=True,
        exit_x=0.65,
        exit_y=1.0,
        entry_x=0.5,
        entry_y=1.0,
        waypoints=(
            (col_x(10, 0.65), row_b_y + node_h + 74),
            (col_x(2, 0.5), row_b_y + node_h + 74),
        ),
    )

    # ── Stall Recovery (Row B: treated like CAPTCHA, NOT programmatic fallback)
    stall_x = left_x + 4 * col_step
    stall_y = 450
    stall_w = node_w
    stall_h = 96
    stall_val = (
        "<div style='text-align:left;line-height:1.4;'>"
        "<span style='font-size:12px;color:#0f172a;'><b>Stall Recovery (like CAPTCHA)</b></span><br/>"
        "<span style='background:#f1f5f9;color:#334155;font-size:9.5px;"
        "padding:1px 6px;border-radius:3px;font-weight:600;'>MEMORY WARN → SUPERVISOR</span>"
        "<div style='margin-top:5px;font-size:10.8px;color:#475569;'>"
        "1. Feed stall fact to Step 5 (1–2 retries)<br/>"
        "2. Escalate to Live Supervisor / human"
        "</div></div>"
    )
    _add_vertex(
        root,
        cell_id="b_stall",
        value=stall_val,
        style=(
            "rounded=1;arcSize=8;whiteSpace=wrap;html=1;align=left;verticalAlign=top;"
            "spacingLeft=10;spacingRight=8;spacingTop=8;spacingBottom=8;"
            "fillColor=#ffffff;strokeColor=#64748b;strokeWidth=1.5;dashed=1;dashPattern=6 4;"
            "fontFamily=Helvetica;"
        ),
        x=stall_x,
        y=stall_y,
        w=stall_w,
        h=stall_h,
    )

    # Row B: Step 6 stall <-> Stall Recovery (jitter / backtrack / live supervisor hint)
    _add_edge(
        root,
        edge_id="stall_escalate",
        source="b5",
        target="b_stall",
        label="on stall ↔ hint / retry",
        color="#64748b",
        dashed=True,
        stroke_w=1.6,
        exit_x=0.35,
        exit_y=0.0,
        entry_x=1.0,
        entry_y=0.5,
        waypoints=((col_x(5, 0.35), stall_y + stall_h // 2),),
        bidirectional=True,
    )

    # ── Cross-Lane Relations (Row A <-> Row B) ───────────────────────────────
    # 1. Design relation: B.6 (VLM Frame Planner) replaces both A.5 (Detect Posts) and A.6 (Framing Rules)
    _add_edge(
        root,
        edge_id="replaces_a5_a6",
        source="a5",
        target="b5",
        label="replaces A.5 + A.6",
        color="#94a3b8",
        dashed=True,
        stroke_w=1.4,
        exit_x=0.68,
        exit_y=1.0,
        entry_x=0.68,
        entry_y=0.0,
    )
    # 2. Post-run A/B validation gate (CLI switch --mode simple vs --mode agent)
    _add_edge(
        root,
        edge_id="ab_compare",
        source="b11",
        target="a11",
        label="paired A/B eval\n(--mode simple vs agent)",
        color="#059669",
        dashed=True,
        stroke_w=2.0,
        exit_x=0.5,
        exit_y=0.0,
        entry_x=0.5,
        entry_y=1.0,
        bidirectional=True,
    )

    # ── Quiet Footnote (bottom-left) ─────────────────────────────────────────
    _add_vertex(
        root,
        cell_id="footnote",
        value=(
            "<span style='font-size:11.5px;color:#475569;'>"
            "<b>Rollout &amp; contingency:</b> Keep Row A (<code>--mode simple</code>) as a selectable CLI baseline for paired A/B tests, not a silent runtime fallback. "
            "Inside Row B (<code>--mode agent</code>), stalls are handled like CAPTCHAs: feed the stall observation into Step 5 for 1–2 on-policy VLM retries, then escalate to the Live Supervisor / human for a distillable hint."
            "</span>"
        ),
        style="text;html=1;align=left;verticalAlign=middle;whiteSpace=wrap;strokeColor=none;fillColor=none;",
        x=left_x,
        y=row_b_y + node_h + 114,
        w=2400,
        h=32,
    )

    ET.indent(mxfile, space="  ")
    return ET.ElementTree(mxfile)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate linear Vii Visual pipeline .drawio diagram."
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = build_diagram()
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

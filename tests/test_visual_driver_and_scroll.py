"""Workflow test for QtWebEngineVisualDriver (visual-only) and multi-band scroll calibration."""

from __future__ import annotations

import asyncio
from pathlib import Path

from assistant.visual.driver import QtWebEngineVisualDriver
from assistant.visual.scroll import (
    CalibratedVisualScroller,
    estimate_vertical_scroll_px,
    frame_pixel_diff,
    is_blank_or_uniform_frame,
)


def _write_test_feed_html(path: Path) -> str:
    """Create a local realistic scrollable feed page with a sticky header and clickable button."""
    cards = []
    colors = ["#2b5b84", "#7a3b69", "#2f6f4e", "#8a5a2b", "#4b4e8a", "#7c3238"]
    for i in range(6):
        c = colors[i % len(colors)]
        cards.append(f"""
            <article class="post" id="post-{i}">
              <div class="meta">Author {i + 1} · {i + 1}h ago</div>
              <h2><a href="https://example.org/post/{i + 1}" style="color:#eef2f7;text-decoration:none;">Post Heading #{i + 1}: Visual Interop Story {i * 17 + 3}</a></h2>
              <p>Unique paragraph content for item {i + 1} discussing accessibility, open feeds,
                 and reliable screenshot-only navigation without touching the DOM tree.</p>
              <svg width="520" height="170" viewBox="0 0 520 170" xmlns="http://www.w3.org/2000/svg">
                <rect width="520" height="170" rx="8" fill="{c}"/>
                <circle cx="{90 + i * 55}" cy="{70 + (i % 3) * 20}" r="34" fill="#f4d35e"/>
                <polygon points="{240 + i * 20},25 {310 + i * 20},145 {190 + i * 20},145" fill="#ee964b"/>
                <text x="24" y="150" fill="#ffffff" font-size="22" font-family="sans-serif">
                  Graphic #{i + 1} — Marker {100 + i * 37}
                </text>
              </svg>
            </article>
            """)
    html = f"""<!doctype html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <style>
        body {{ margin: 0; background: #14171c; color: #eef2f7; font-family: sans-serif; }}
        header {{
          position: fixed; top: 0; left: 0; right: 0; height: 56px;
          background: #1f242d; border-bottom: 1px solid #333a47;
          display: flex; align-items: center; justify-content: space-between;
          padding: 0 24px; z-index: 10;
        }}
        #toggle-btn {{
          background: #3b82f6; color: white; border: none; border-radius: 6px;
          padding: 8px 16px; font-size: 14px; cursor: pointer;
        }}
        main {{ width: 640px; margin: 76px auto 60px auto; }}
        .post {{
          background: #1e232b; border: 1px solid #2f3644; border-radius: 10px;
          padding: 18px; margin-bottom: 22px;
        }}
        .meta {{ color: #9aa5b5; font-size: 13px; margin-bottom: 6px; }}
        h2 {{ margin: 0 0 8px 0; font-size: 20px; }}
        p {{ margin: 0 0 12px 0; line-height: 1.45; color: #d5dce6; }}
      </style>
    </head>
    <body>
      <header>
        <strong>Sticky Feed Header</strong>
        <button id="toggle-btn" onclick="this.style.background='#22c55e'; this.textContent='CLICKED OK';">
          Click Target
        </button>
      </header>
      <main>{''.join(cards)}</main>
    </body>
    </html>"""
    path.write_text(html, encoding="utf-8")
    return path.as_uri()


def test_qtwebengine_visual_capture_click_and_scroll_calibration(
    tmp_path: Path,
) -> None:
    url = _write_test_feed_html(tmp_path / "feed.html")

    async def _run() -> None:
        driver = QtWebEngineVisualDriver(
            viewport=(1024, 720),
            visible=False,
            profile_dir=tmp_path / "profile",
        )
        try:
            # 1. Open page and verify non-blank capture with valid geometry
            await driver.open_url(url)
            frame0 = await driver.wait_visual_settle(min_wait_s=0.35, max_wait_s=3.0)
            assert not is_blank_or_uniform_frame(frame0)
            assert frame0.logical_width == 1024
            assert frame0.logical_height == 720
            assert frame0.dpr >= 1.0

            # 1b. Native hover-link probe reads href from QWebEnginePage.linkHovered (zero JS/DOM)
            # First post heading link sits inside main (x~340, y~126)
            hovered_url = await driver.probe_link_at(340, 126)
            assert (
                hovered_url == "https://example.org/post/1"
            ), f"Got hovered_url={hovered_url!r}"

            # 2. Synthetic click on top-right button visibly changes rendered pixels
            # Button sits near x=940, y=28 inside the 56px header
            await driver.click(940, 28)
            frame_clicked = await driver.wait_visual_settle(
                min_wait_s=0.25, max_wait_s=2.0
            )
            assert frame_pixel_diff(frame0, frame_clicked) > 0.0005

            # 3. Synthetic wheel scroll moves feed downward despite the fixed sticky header
            scroller = CalibratedVisualScroller(probe_delta_y=-240)
            out1 = await scroller.scroll_down(driver, frame_clicked)
            assert (
                out1.estimate.status == "moved"
            ), f"Unexpected scroll estimate: {out1.estimate}"
            assert out1.estimate.dy_px > 40.0
            assert scroller.calibrated

            # 4. Second calibrated scroll advances further and agrees across textured bands
            out2 = await scroller.scroll_down(
                driver, out1.frame_after, desired_px=260.0
            )
            assert (
                out2.estimate.status == "moved"
            ), f"Unexpected second scroll: {out2.estimate}"
            assert out2.estimate.dy_px > 40.0

            # 5. Identical frame comparison reports stationary (not moved)
            same_est = estimate_vertical_scroll_px(
                out2.frame_after.to_pil(), out2.frame_after.to_pil()
            )
            assert same_est.status == "stationary"
            assert abs(same_est.dy_px) < 1.0
        finally:
            await driver.close()

    asyncio.run(_run())

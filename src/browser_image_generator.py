"""Test-browser visual studio and external AI generator controller for Implementation Timeline visuals."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Callable

from PIL import Image

from config import CONFIG
from src.timeline_prompt_builder import TimelinePromptSpec
from src.timeline_visual_planner import PlannedVisual, TimelineVisualPlan


logger = logging.getLogger(__name__)

_PHASE_PALETTE = [
    ("#1B365D", "#DCE7F5"),  # Deep corporate navy
    ("#0F766E", "#CCFBF1"),  # Teal
    ("#1D4ED8", "#DBEAFE"),  # Royal blue
    ("#7C3AED", "#EDE9FE"),  # Indigo violet
    ("#B45309", "#FEF3C7"),  # Amber ochre
    ("#0369A1", "#E0F2FE"),  # Sky steel
]

_WIN_BROWSER_CANDIDATES = (
    "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "/mnt/c/Program Files/Microsoft/Edge/Application/msedge.exe",
)


@dataclass
class TimelineImageArtifact:
    """Generated timeline image artifact ready for preview and .docx embedding."""

    visual_id: str
    role: str
    title: str
    caption: str
    image_path: Path
    prompt_text: str
    backend_used: str
    width_px: int = 0
    height_px: int = 0


def _fmt_coord(val: float) -> str:
    """Format numeric timeline axis ticks without unnecessary decimals."""
    return str(int(val)) if float(val).is_integer() else f"{val:.1f}"


def _build_tick_values(total_span: float) -> list[float]:
    """Choose clean evenly spaced axis tick marks for any span magnitude."""
    span = max(1.0, float(total_span))
    if span <= 12:
        step = 1.0
    elif span <= 30:
        step = 5.0 if span > 15 else 2.0
    elif span <= 90:
        step = 10.0
    else:
        step = max(10.0, round(span / 8.0, -1))
    ticks: list[float] = []
    cur = 0.0
    while cur < span - 1e-6:
        ticks.append(cur)
        cur += step
    ticks.append(span)
    return ticks


def _render_gantt_card_html(
    plan: TimelineVisualPlan,
    visual: PlannedVisual,
    canvas_id: str,
    include_inline_subitems: bool,
) -> tuple[str, int]:
    """Render an HTML/CSS high-precision Gantt roadmap card and estimate optimal pixel height."""
    span = max(1.0, plan.total_span)
    ticks = _build_tick_values(span)

    tick_labels_html = []
    grid_lines_html = []
    for tick in ticks:
        pct = min(100.0, max(0.0, (tick / span) * 100.0))
        label = "0" if tick == 0 else _fmt_coord(tick)
        align_transform = (
            "translateX(0%)" if pct <= 1 else ("translateX(-100%)" if pct >= 99 else "translateX(-50%)")
        )
        tick_labels_html.append(
            f'<div class="tick-label" style="left:{pct:.2f}%;transform:{align_transform};">{escape(label)}</div>'
        )
        grid_lines_html.append(f'<div class="grid-line" style="left:{pct:.2f}%;"></div>')

    rows_html: list[str] = []
    estimated_height = 230
    for idx, item in enumerate(plan.items):
        color_hex, soft_hex = _PHASE_PALETTE[idx % len(_PHASE_PALETTE)]
        left_pct = min(98.0, max(0.0, (item.start_value / span) * 100.0))
        width_pct = max(4.5, min(100.0 - left_pct, ((item.end_value - item.start_value) / span) * 100.0))
        marker_pct = min(99.2, max(0.8, left_pct + width_pct))

        code_badge = (
            f'<span class="code-pill" style="background:{soft_hex};color:{color_hex};border-color:{color_hex}33;">'
            f'{escape(item.code or str(item.index))}</span>'
        )
        sub_preview = ""
        if include_inline_subitems and item.sub_items:
            shown = " • ".join(item.sub_items[:3]) + (f" (+{len(item.sub_items) - 3} more)" if len(item.sub_items) > 3 else "")
            sub_preview = f'<div class="sub-line">{escape(shown)}</div>'
            estimated_height += 20

        dur_text = item.duration_label if item.duration_label != "Not specified" else ""
        dl_text = item.deadline_label if item.deadline_label != "Not specified" else ""
        bar_label = escape(dur_text) if width_pct >= 14 else ""

        rows_html.append(
            f"""
            <div class="gantt-row {'alt' if idx % 2 else ''}">
              <div class="task-col">
                <div class="task-head">{code_badge}<span class="task-title">{escape(item.title)}</span></div>
                {sub_preview}
                <div class="task-meta">
                  {f'<span class="meta-chip">Duration: {escape(dur_text)}</span>' if dur_text else ''}
                  {f'<span class="meta-chip dl">Target: {escape(dl_text)}</span>' if dl_text else ''}
                </div>
              </div>
              <div class="track-col">
                {''.join(grid_lines_html)}
                <div class="gantt-bar" style="left:{left_pct:.2f}%;width:{width_pct:.2f}%;background:{color_hex};">
                  <span>{bar_label}</span>
                </div>
                <div class="milestone-pin" style="left:{marker_pct:.2f}%;background:{color_hex};"></div>
              </div>
            </div>
            """
        )
        title_lines = max(1, (len(item.title) // 34) + 1)
        estimated_height += 64 + (title_lines * 20)

    unit_caption = (
        f"Total Horizon: {_fmt_coord(span)} {plan.axis_label}"
        if plan.axis_unit != "step"
        else f"{len(plan.items)} Implementation Stages"
    )

    html = f"""
    <section id="{escape(canvas_id)}" class="diagram-canvas">
      <div class="card-header">
        <div>
          <div class="eyebrow">{escape(plan.project_name)}</div>
          <h2>{escape(visual.title)}</h2>
        </div>
        <div class="summary-badges">
          <span class="badge-navy">{len(plan.items)} Deliverables</span>
          <span class="badge-light">{escape(unit_caption)}</span>
        </div>
      </div>
      <div class="axis-header">
        <div class="axis-title-col">Deliverable / Activity</div>
        <div class="axis-track-col">
          <div class="axis-unit-title">{escape(plan.axis_label)}</div>
          <div class="tick-strip">{''.join(tick_labels_html)}</div>
        </div>
      </div>
      <div class="gantt-body">
        {''.join(rows_html)}
      </div>
    </section>
    """
    return html, max(540, estimated_height)


def _render_breakdown_card_html(
    plan: TimelineVisualPlan,
    visual: PlannedVisual,
    canvas_id: str,
) -> tuple[str, int]:
    """Render an HTML/CSS modular workstream and sub-deliverable breakdown card grid."""
    cols = 2 if len(plan.items) <= 6 else 3
    cards_html: list[str] = []
    max_sub_count = 0

    for idx, item in enumerate(plan.items):
        color_hex, soft_hex = _PHASE_PALETTE[idx % len(_PHASE_PALETTE)]
        max_sub_count = max(max_sub_count, len(item.sub_items))
        badge_label = item.code or f"Stage {item.index}"
        timing_bits = [b for b in (item.deadline_label, item.duration_label) if b and b != "Not specified"]
        timing_str = " • ".join(timing_bits) if timing_bits else "Scheduled deliverable"

        if item.sub_items:
            bullets = "".join(f"<li>{escape(sub)}</li>" for sub in item.sub_items)
            body_html = f'<ul class="workstream-list">{bullets}</ul>'
        else:
            body_html = (
                f'<p class="workstream-desc">Primary deliverable checkpoint targeting '
                f'<strong>{escape(item.deadline_label)}</strong>'
                f'{f" ({escape(item.duration_label)})" if item.duration_label != "Not specified" else ""}.</p>'
            )

        cards_html.append(
            f"""
            <article class="ws-card" style="border-top:4px solid {color_hex};">
              <div class="ws-card-top">
                <span class="code-pill" style="background:{soft_hex};color:{color_hex};">{escape(badge_label)}</span>
                <span class="ws-timing">{escape(timing_str)}</span>
              </div>
              <h3>{escape(item.title)}</h3>
              {body_html}
            </article>
            """
        )

    grid_rows = (len(plan.items) + cols - 1) // cols
    estimated_height = 200 + grid_rows * (155 + max_sub_count * 22)

    html = f"""
    <section id="{escape(canvas_id)}" class="diagram-canvas">
      <div class="card-header">
        <div>
          <div class="eyebrow">{escape(plan.project_name)}</div>
          <h2>{escape(visual.title)}</h2>
        </div>
        <div class="summary-badges">
          <span class="badge-navy">Workstream Breakdown</span>
          <span class="badge-light">{len(plan.items)} Deliverables</span>
        </div>
      </div>
      <div class="ws-grid" style="grid-template-columns:repeat({cols}, minmax(0, 1fr));">
        {''.join(cards_html)}
      </div>
    </section>
    """
    return html, max(560, estimated_height)


_STUDIO_CSS = """
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  background: #EDF2F7;
  font-family: "Segoe UI", "Liberation Sans", Arial, sans-serif;
  color: #111827;
}
body.capture-only {
  padding: 0;
  background: #FFFFFF;
}
.studio-toolbar {
  max-width: 1320px;
  margin: 0 auto 22px auto;
  background: #1B365D;
  color: #FFFFFF;
  border-radius: 12px;
  padding: 18px 22px;
  box-shadow: 0 8px 24px rgba(17, 24, 39, 0.14);
}
.studio-toolbar h1 {
  margin: 0 0 6px 0;
  font-size: 18px;
}
.studio-toolbar p {
  margin: 0 0 12px 0;
  font-size: 13px;
  color: #CBD5E1;
}
.prompt-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 12px;
}
.prompt-card {
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: 8px;
  padding: 10px 12px;
}
.prompt-card-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
  font-size: 12px;
  font-weight: 600;
  color: #93C5FD;
}
.prompt-card pre {
  margin: 0;
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 11px;
  line-height: 1.4;
  max-height: 120px;
  overflow-y: auto;
  color: #F8FAFC;
  font-family: Consolas, monospace;
}
.copy-btn {
  background: #2563EB;
  color: #FFFFFF;
  border: none;
  border-radius: 5px;
  padding: 4px 10px;
  font-size: 11px;
  cursor: pointer;
}
.diagram-stack {
  max-width: 1320px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 24px;
}
body.capture-only .diagram-stack {
  max-width: none;
  width: 1320px;
  margin: 0;
}
.diagram-canvas {
  width: 1320px;
  background: #FFFFFF;
  border: 1px solid #CBD5E1;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
}
body.capture-only .diagram-canvas {
  border-radius: 0;
  border: 1px solid #E2E8F0;
  box-shadow: none;
}
.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  padding: 18px 24px;
  background: linear-gradient(135deg, #1B365D 0%, #24477A 100%);
  color: #FFFFFF;
}
.eyebrow {
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: #BFDBFE;
  margin-bottom: 4px;
}
.card-header h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  color: #FFFFFF;
}
.summary-badges {
  display: flex;
  gap: 8px;
  flex-shrink: 0;
}
.badge-navy {
  background: rgba(255, 255, 255, 0.16);
  border: 1px solid rgba(255, 255, 255, 0.25);
  color: #FFFFFF;
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
}
.badge-light {
  background: #F4F7FA;
  color: #1B365D;
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
}
.axis-header {
  display: grid;
  grid-template-columns: 440px 1fr;
  background: #F8FAFC;
  border-bottom: 2px solid #CBD5E1;
  padding: 10px 20px;
  align-items: end;
}
.axis-title-col {
  font-size: 12px;
  font-weight: 700;
  color: #334155;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.axis-track-col {
  padding-left: 16px;
}
.axis-unit-title {
  text-align: center;
  font-size: 11px;
  font-weight: 700;
  color: #475569;
  text-transform: uppercase;
  margin-bottom: 4px;
}
.tick-strip {
  position: relative;
  height: 18px;
}
.tick-label {
  position: absolute;
  top: 0;
  font-size: 11px;
  font-weight: 700;
  color: #1E293B;
}
.gantt-row {
  display: grid;
  grid-template-columns: 440px 1fr;
  padding: 14px 20px;
  border-bottom: 1px solid #E2E8F0;
  align-items: center;
}
.gantt-row.alt {
  background: #F4F7FA;
}
.task-col {
  padding-right: 18px;
}
.task-head {
  display: flex;
  align-items: flex-start;
  gap: 8px;
}
.code-pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  border: 1px solid transparent;
  flex-shrink: 0;
  margin-top: 2px;
}
.task-title {
  font-size: 14px;
  font-weight: 700;
  color: #111827;
  line-height: 1.35;
}
.sub-line {
  margin-top: 4px;
  font-size: 11.5px;
  color: #475569;
  line-height: 1.35;
}
.task-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}
.meta-chip {
  font-size: 11px;
  font-weight: 600;
  color: #334155;
  background: #E2E8F0;
  padding: 2px 8px;
  border-radius: 4px;
}
.meta-chip.dl {
  background: #DBEAFE;
  color: #1E3A8A;
}
.track-col {
  position: relative;
  height: 40px;
  margin-left: 16px;
  background: rgba(255, 255, 255, 0.72);
  border-radius: 6px;
  border: 1px solid #E2E8F0;
}
.grid-line {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 1px;
  background: #E2E8F0;
}
.gantt-bar {
  position: absolute;
  top: 8px;
  height: 22px;
  border-radius: 6px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #FFFFFF;
  font-size: 11px;
  font-weight: 700;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.16);
  z-index: 2;
}
.milestone-pin {
  position: absolute;
  top: 12px;
  width: 14px;
  height: 14px;
  transform: translateX(-50%) rotate(45deg);
  border: 2px solid #FFFFFF;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.25);
  z-index: 3;
}
.ws-grid {
  display: grid;
  gap: 16px;
  padding: 20px 24px 24px 24px;
  background: #F8FAFC;
}
.ws-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 10px;
  padding: 14px 16px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.ws-card-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.ws-timing {
  font-size: 11.5px;
  font-weight: 700;
  color: #1B365D;
}
.ws-card h3 {
  margin: 0 0 8px 0;
  font-size: 14.5px;
  font-weight: 700;
  color: #111827;
  line-height: 1.35;
}
.workstream-list {
  margin: 0;
  padding-left: 18px;
  font-size: 12px;
  line-height: 1.45;
  color: #334155;
}
.workstream-list li {
  margin-bottom: 3px;
}
.workstream-desc {
  margin: 0;
  font-size: 12px;
  line-height: 1.45;
  color: #475569;
}
"""


def _build_studio_html(
    plan: TimelineVisualPlan,
    prompt_specs: list[TimelinePromptSpec],
    canvas_blocks: list[tuple[PlannedVisual, str]],
    include_toolbar: bool = True,
) -> str:
    """Assemble either the full interactive test-browser studio page or a single clean canvas page."""
    toolbar_html = ""
    if include_toolbar:
        prompt_cards = []
        for idx, spec in enumerate(prompt_specs):
            prompt_json = json.dumps(spec.prompt_text)
            prompt_cards.append(
                f"""
                <div class="prompt-card">
                  <div class="prompt-card-head">
                    <span>Prompt {idx + 1}: {escape(spec.title)}</span>
                    <button class="copy-btn" onclick='navigator.clipboard.writeText({prompt_json});this.textContent="Copied!";'>Copy Prompt</button>
                  </div>
                  <pre>{escape(spec.prompt_text)}</pre>
                </div>
                """
            )
        toolbar_html = f"""
        <header class="studio-toolbar">
          <h1>VeriDoc AI — Dynamic Implementation Timeline Visual Studio (Test Browser)</h1>
          <p>Automatically planned <strong>{len(canvas_blocks)}</strong> visual(s) directly from the generated .docx Implementation Timeline table.</p>
          <div class="prompt-grid">{''.join(prompt_cards)}</div>
        </header>
        """

    body_cls = "" if include_toolbar else ' class="capture-only"'
    canvases = "\n".join(html for _, html in canvas_blocks)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        f"<title>VeriDoc Timeline Studio — {escape(plan.project_name)}</title>"
        f"<style>{_STUDIO_CSS}</style></head>"
        f"<body{body_cls}>{toolbar_html}<main class='diagram-stack'>{canvases}</main></body></html>"
    )


def _find_windows_browser() -> str | None:
    """Locate an installed Windows Chrome or Edge binary when running inside WSL2."""
    for candidate in _WIN_BROWSER_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def _to_win_path(path: Path) -> str:
    """Convert a WSL path to a resolved absolute Windows NTFS path via wslpath."""
    return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()


def _ensure_display_env() -> dict[str, str] | None:
    """Provide DISPLAY=:0 when WSLg X socket exists so headful Playwright windows open visibly."""
    env = dict(os.environ)
    if not env.get("DISPLAY") and Path("/mnt/wslg/.X11-unix/X0").exists():
        env["DISPLAY"] = ":0"
    return env


def _measure_png_dimensions(path: Path) -> tuple[int, int]:
    """Read pixel width and height of a PNG image cleanly."""
    with Image.open(path) as img:
        return img.size


def _crop_canvas_whitespace(png_path: Path, expected_width: int = 1320) -> None:
    """Trim trailing blank white canvas margin below the rendered diagram border."""
    with Image.open(png_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        bottom = h
        for y in range(h - 1, 0, -1):
            row_diff = any(
                abs(rgb.getpixel((x, y))[c] - 255) > 8
                for x in range(4, max(5, w - 4), 10)
                for c in range(3)
            )
            if row_diff:
                bottom = min(h, y + 6)
                break
        if bottom < h - 4:
            target_w = min(w, expected_width * 2 if w > expected_width else w)
            img.crop((0, 0, target_w, bottom)).save(png_path)


def _render_via_playwright(
    studio_html_path: Path,
    canvas_entries: list[tuple[PlannedVisual, TimelinePromptSpec, str, int]],
    output_dir: Path,
    headless: bool,
    preview_seconds: float,
) -> list[TimelineImageArtifact]:
    """Render crisp HiDPI diagram PNG(s) using Playwright Chromium (headful when enabled)."""
    from playwright.sync_api import sync_playwright

    env = _ensure_display_env()
    if env and env.get("DISPLAY") and not os.environ.get("DISPLAY"):
        os.environ["DISPLAY"] = env["DISPLAY"]

    artifacts: list[TimelineImageArtifact] = []
    with sync_playwright() as p:
        launch_headless = headless or (platform.system() == "Linux" and not os.environ.get("DISPLAY"))
        browser = p.chromium.launch(headless=launch_headless)
        try:
            context = browser.new_context(
                viewport={"width": 1400, "height": 960},
                device_scale_factor=2,
            )
            page = context.new_page()
            page.goto(studio_html_path.resolve().as_uri(), wait_until="load")
            page.wait_for_timeout(350)

            for visual, spec, canvas_id, _est_h in canvas_entries:
                png_path = output_dir / f"{visual.visual_id}.png"
                locator = page.locator(f"#{canvas_id}")
                locator.scroll_into_view_if_needed()
                locator.screenshot(path=str(png_path), animations="disabled")
                w, h = _measure_png_dimensions(png_path)
                artifacts.append(
                    TimelineImageArtifact(
                        visual_id=visual.visual_id,
                        role=visual.role,
                        title=visual.title,
                        caption=visual.caption,
                        image_path=png_path,
                        prompt_text=spec.prompt_text,
                        backend_used="playwright_local_studio",
                        width_px=w,
                        height_px=h,
                    )
                )
            if not launch_headless and preview_seconds > 0:
                page.wait_for_timeout(int(preview_seconds * 1000))
        finally:
            browser.close()
    return artifacts


def _copy_to_clipboard_best_effort(text: str) -> bool:
    """Copy prompt text to the Windows clipboard via clip.exe when available under WSL2."""
    if not text:
        return False
    for cmd in (["clip.exe"], ["xclip", "-selection", "clipboard"]):
        try:
            proc = subprocess.run(cmd, input=text, text=True, timeout=3, check=False)
            if proc.returncode == 0:
                return True
        except Exception:
            continue
    return False


def _render_via_wsl_windows_browser(
    plan: TimelineVisualPlan,
    prompt_specs: list[TimelinePromptSpec],
    studio_html_path: Path,
    canvas_entries: list[tuple[PlannedVisual, TimelinePromptSpec, str, int]],
    canvas_html_map: dict[str, str],
    output_dir: Path,
    headless: bool,
    preview_seconds: float,
) -> list[TimelineImageArtifact]:
    """Open visible Windows Chrome/Edge test browser from WSL2 and render clean HiDPI PNG captures."""
    win_browser = _find_windows_browser()
    if not win_browser:
        raise RuntimeError(
            "Playwright Chromium requires system library 'libasound2t64' in WSL "
            "(run: sudo playwright install-deps chromium), and no Windows Chrome/Edge fallback was found."
        )

    # IMPORTANT: Keep preview and headless capture profiles separate so an open preview window
    # does not intercept or lock --headless=new --screenshot invocations via Chrome's profile lock.
    preview_prof_dir = output_dir / "_win_preview_profile"
    capture_prof_dir = output_dir / "_win_capture_profile"
    preview_prof_dir.mkdir(parents=True, exist_ok=True)
    capture_prof_dir.mkdir(parents=True, exist_ok=True)
    win_preview_prof = _to_win_path(preview_prof_dir)
    win_capture_prof = _to_win_path(capture_prof_dir)

    # Launch the visible test browser window on the Windows desktop showing the studio & prompt(s).
    if not headless:
        win_studio = _to_win_path(studio_html_path)
        try:
            subprocess.Popen(
                [
                    win_browser,
                    f"--app=file:///{win_studio}",
                    "--window-size=1420,940",
                    f"--user-data-dir={win_preview_prof}",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if preview_seconds > 0:
                time.sleep(min(preview_seconds, 1.5))
        except Exception as exc:
            logger.warning("Could not open visible Windows Chrome window: %s", exc)

    artifacts: list[TimelineImageArtifact] = []
    for visual, spec, canvas_id, est_h in canvas_entries:
        capture_html_path = output_dir / f"_capture_{visual.visual_id}.html"
        capture_html = _build_studio_html(
            plan=plan,
            prompt_specs=[spec],
            canvas_blocks=[(visual, canvas_html_map[canvas_id])],
            include_toolbar=False,
        )
        capture_html_path.write_text(capture_html, encoding="utf-8")

        png_path = output_dir / f"{visual.visual_id}.png"
        win_html = _to_win_path(capture_html_path)
        win_png = _to_win_path(png_path)
        cap_height = max(820, min(4000, est_h + 360))

        proc = subprocess.run(
            [
                win_browser,
                "--headless=new",
                "--disable-gpu",
                "--force-device-scale-factor=2",
                f"--window-size=1320,{cap_height}",
                f"--user-data-dir={win_capture_prof}",
                "--no-first-run",
                "--no-default-browser-check",
                f"--screenshot={win_png}",
                f"file:///{win_html}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        capture_html_path.unlink(missing_ok=True)
        if proc.returncode != 0 or not png_path.exists():
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit code {proc.returncode}"
            raise RuntimeError(f"Browser capture failed for {visual.visual_id}: {detail}")

        _crop_canvas_whitespace(png_path, expected_width=1320)
        w, h = _measure_png_dimensions(png_path)
        artifacts.append(
            TimelineImageArtifact(
                visual_id=visual.visual_id,
                role=visual.role,
                title=visual.title,
                caption=visual.caption,
                image_path=png_path,
                prompt_text=spec.prompt_text,
                backend_used="windows_chrome_studio_fallback",
                width_px=w,
                height_px=h,
            )
        )
    return artifacts


def _launch_external_generator_browser(
    prompt_specs: list[TimelinePromptSpec],
    external_url: str,
    profile_dir: Path,
    downloads_dir: Path,
    wait_timeout_sec: int = 180,
    progress: Callable[[str], None] | None = None,
) -> list[TimelineImageArtifact]:
    """Open an external AI image generator in a persistent test browser with prompt auto-fill & download capture."""
    from playwright.sync_api import sync_playwright

    def _log(msg: str) -> None:
        if progress:
            progress(msg)

    profile_dir.mkdir(parents=True, exist_ok=True)
    downloads_dir.mkdir(parents=True, exist_ok=True)

    try:
        env = _ensure_display_env()
        if env and env.get("DISPLAY") and not os.environ.get("DISPLAY"):
            os.environ["DISPLAY"] = env["DISPLAY"]
        if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
            raise RuntimeError("No DISPLAY found for visible external test browser.")

        _log(f"Opening visible test browser at {external_url}...")
        collected: list[TimelineImageArtifact] = []
        with sync_playwright() as p:
            context = p.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                headless=False,
                accept_downloads=True,
                viewport={"width": 1360, "height": 900},
            )
            page = context.pages[0] if context.pages else context.new_page()
            captured_downloads: list[Path] = []

            def _on_download(download) -> None:
                idx = len(captured_downloads)
                target = downloads_dir / f"external_visual_{idx + 1}_{download.suggested_filename}"
                download.save_as(str(target))
                captured_downloads.append(target)

            page.on("download", _on_download)
            page.goto(external_url, wait_until="domcontentloaded", timeout=45000)

            primary_prompt = prompt_specs[0].prompt_text
            if "chatgpt.com" in external_url.casefold() and not primary_prompt.casefold().startswith("create an image"):
                primary_prompt = f"Create an image: {primary_prompt}"
            _copy_to_clipboard_best_effort(primary_prompt)

            # Inject prompt cleanly into visible prompt box when available, and also write companion prompt file.
            prompt_note_path = downloads_dir / "generated_prompts.txt"
            prompt_note_path.write_text(
                "\n\n" + ("=" * 60 + "\n\n").join(f"[{s.title}]\n{s.prompt_text}" for s in prompt_specs),
                encoding="utf-8",
            )

            try:
                page.wait_for_timeout(1500)
                filled = False
                for selector in (
                    "#prompt-textarea",
                    "div#prompt-textarea[contenteditable='true']",
                    "textarea[placeholder]",
                    "div[contenteditable='true'][role='textbox']",
                    "textarea",
                ):
                    loc = page.locator(selector).first
                    if loc.count() > 0 and loc.is_visible():
                        loc.click()
                        loc.fill(primary_prompt)
                        filled = True
                        break
                if filled:
                    _log(
                        "Prompt pre-filled in test browser. Complete login/generation if needed and click Download "
                        "to save the PNG image(s)."
                    )
                else:
                    _log(
                        "Test browser opened (prompt copied to clipboard). Paste the prompt, generate your image(s), "
                        "and download the PNG file(s)."
                    )
            except Exception as fill_exc:
                logger.info("Prompt auto-fill skipped on external site: %s", fill_exc)

            deadline = time.monotonic() + max(15, wait_timeout_sec)
            target_count = len(prompt_specs)
            while time.monotonic() < deadline:
                if len(captured_downloads) >= target_count:
                    break
                # Check if browser window was closed by user after downloading 1+ image.
                if page.is_closed():
                    break
                page.wait_for_timeout(1000)

            context.close()

        for p_idx, dl_path in enumerate(captured_downloads):
            if dl_path.suffix.casefold() in {".png", ".jpg", ".jpeg", ".webp"} and dl_path.exists():
                spec = prompt_specs[min(p_idx, len(prompt_specs) - 1)]
                w, h = _measure_png_dimensions(dl_path)
                collected.append(
                    TimelineImageArtifact(
                        visual_id=spec.visual_id if p_idx < len(prompt_specs) else f"external_{p_idx + 1}",
                        role=spec.role,
                        title=spec.title,
                        caption=spec.caption,
                        image_path=dl_path,
                        prompt_text=spec.prompt_text,
                        backend_used="playwright_external_browser",
                        width_px=w,
                        height_px=h,
                    )
                )
        return collected
    except Exception as exc:
        # In WSL2 without libasound2t64, still copy prompt and open Windows Chrome cleanly to external_url.
        win_browser = _find_windows_browser()
        if win_browser and "libasound" in str(exc):
            primary_prompt = prompt_specs[0].prompt_text
            if "chatgpt.com" in external_url.casefold():
                primary_prompt = f"Create an image: {primary_prompt}"
            _copy_to_clipboard_best_effort(primary_prompt)
            win_prof = _to_win_path(profile_dir)
            subprocess.Popen(
                [win_browser, "--new-window", external_url, f"--user-data-dir={win_prof}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            raise RuntimeError(
                "Opened ChatGPT / external generator in Windows Chrome with the dynamic prompt copied to your clipboard. "
                "(For hands-free Playwright auto-paste inside WSL, run: sudo playwright install-deps chromium.) "
                "Generate and download the image in Chrome, then upload it in 'Timeline Visuals (.docx Embedder)' to paste right before the table."
            ) from exc
        raise


def generate_timeline_images_in_browser(
    plan: TimelineVisualPlan,
    prompt_specs: list[TimelinePromptSpec],
    output_dir: Path | str | None = None,
    backend: str | None = None,
    external_url: str | None = None,
    headless: bool | None = None,
    preview_seconds: float = 2.5,
    progress: Callable[[str], None] | None = None,
) -> list[TimelineImageArtifact]:
    """Open the configured test browser to generate 1-2 suitable PNG images for the timeline."""
    if not plan.items or not plan.visuals or not prompt_specs:
        return []

    target_dir = (Path(output_dir) if output_dir else Path("outputs") / "timeline_visuals" / "latest").resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous PNGs from same run directory so stale images never linger.
    for old in target_dir.glob("*.png"):
        old.unlink(missing_ok=True)

    chosen_backend = (backend or CONFIG.timeline_visual_backend).strip().casefold()
    use_headless = CONFIG.browser_headless if headless is None else headless

    if chosen_backend == "external_browser":
        target_url = (external_url or CONFIG.external_image_gen_url).strip()
        profile_path = Path(CONFIG.browser_profile_dir).resolve()
        external_artifacts = _launch_external_generator_browser(
            prompt_specs=prompt_specs,
            external_url=target_url,
            profile_dir=profile_path,
            downloads_dir=target_dir,
            progress=progress,
        )
        if external_artifacts:
            return external_artifacts
        raise RuntimeError(
            "No image files were downloaded before closing the external test browser. "
            "Upload downloaded PNG(s) manually or switch to 'Local Browser Studio'."
        )

    # Default / Primary Hybrid Mode: Render the interactive Prompt + Timeline Visual Studio inside a test browser.
    canvas_blocks: list[tuple[PlannedVisual, str]] = []
    canvas_entries: list[tuple[PlannedVisual, TimelinePromptSpec, str, int]] = []
    canvas_html_map: dict[str, str] = {}

    for idx, (visual, spec) in enumerate(zip(plan.visuals, prompt_specs)):
        canvas_id = f"canvas_{idx}_{visual.visual_id}"
        if visual.role == "deliverable_breakdown":
            block_html, est_h = _render_breakdown_card_html(plan, visual, canvas_id=canvas_id)
        else:
            block_html, est_h = _render_gantt_card_html(
                plan,
                visual,
                canvas_id=canvas_id,
                include_inline_subitems=(visual.role == "timeline_overview"),
            )
        canvas_blocks.append((visual, block_html))
        canvas_entries.append((visual, spec, canvas_id, est_h))
        canvas_html_map[canvas_id] = block_html

    studio_html_path = target_dir / "timeline_visual_studio.html"
    studio_html_path.write_text(
        _build_studio_html(
            plan=plan,
            prompt_specs=prompt_specs,
            canvas_blocks=canvas_blocks,
            include_toolbar=True,
        ),
        encoding="utf-8",
    )

    if progress:
        progress(f"Opening Chromium test browser to generate {len(canvas_entries)} timeline visual(s)...")

    try:
        return _render_via_playwright(
            studio_html_path=studio_html_path,
            canvas_entries=canvas_entries,
            output_dir=target_dir,
            headless=use_headless,
            preview_seconds=preview_seconds,
        )
    except Exception as pw_exc:
        if platform.system() == "Linux" and _find_windows_browser():
            logger.info("Playwright Chromium unavailable (%s); falling back to Windows Chrome studio bridge.", pw_exc)
            return _render_via_wsl_windows_browser(
                plan=plan,
                prompt_specs=prompt_specs,
                studio_html_path=studio_html_path,
                canvas_entries=canvas_entries,
                canvas_html_map=canvas_html_map,
                output_dir=target_dir,
                headless=use_headless,
                preview_seconds=preview_seconds,
            )
        raise

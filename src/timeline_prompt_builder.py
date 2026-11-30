"""Dynamic visual generation prompt builder from parsed Implementation Timeline plans."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re

from ollama import Client

from config import CONFIG
from src.timeline_visual_planner import PlannedTimelineItem, PlannedVisual, TimelineVisualPlan


logger = logging.getLogger(__name__)


@dataclass
class TimelinePromptSpec:
    """Dynamically built prompt and metadata for a single timeline image."""

    visual_id: str
    role: str
    title: str
    caption: str
    prompt_text: str
    rationale: str


def _format_num(val: float) -> str:
    """Format coordinate numbers cleanly without trailing .0."""
    return str(int(val)) if float(val).is_integer() else f"{val:.1f}"


def _format_gantt_row(item: PlannedTimelineItem, axis_unit: str) -> str:
    """Format a single Gantt bar row cleanly with exact interval, duration, and deadline."""
    prefix = f"[{item.code}] " if item.code else f"{item.index}. "
    span_note = (
        f"{axis_unit.title()} {_format_num(item.start_value)} to {_format_num(item.end_value)}"
        if axis_unit != "step"
        else f"Stage {item.index}"
    )
    sub_suffix = f" ({len(item.sub_items)} sub-deliverables)" if item.sub_items else ""
    return (
        f"- {prefix}{item.title}{sub_suffix} | Time Span: {span_note} | "
        f"Duration: {item.duration_label} | Deadline: {item.deadline_label}"
    )


def _format_breakdown_row(item: PlannedTimelineItem) -> str:
    """Format a deliverable workstream block with any sub-deliverables."""
    prefix = f"[{item.code}] " if item.code else f"{item.index}. "
    header = f"- {prefix}{item.title} (Duration: {item.duration_label}, Target: {item.deadline_label})"
    if not item.sub_items:
        return header
    children = "\n".join(f"    * {sub}" for sub in item.sub_items)
    return f"{header}\n{children}"


def _build_deterministic_prompt(plan: TimelineVisualPlan, visual: PlannedVisual) -> str:
    """Construct a complete, verbatim-grounded visual prompt for an image/diagram generator."""
    project = (plan.project_name or "Project Summary").strip()
    total_label = f"{_format_num(plan.total_span)} {plan.axis_label.lower()}" if plan.axis_unit != "step" else f"{len(plan.items)} sequential stages"

    if visual.role == "deliverable_breakdown":
        rows_block = "\n".join(_format_breakdown_row(item) for item in plan.items)
        return (
            f"Create a clean, executive landscape 16:9 infographic diagram titled "
            f"\"{visual.title} — {project}\".\n"
            f"Purpose: Clearly organize every implementation deliverable and its sub-workstreams "
            f"on a crisp white background matching a corporate Word report palette "
            f"(deep navy #1B365D headers, steel blue #2E5B9A accents, soft slate #F4F7FA cards, dark charcoal #111827 text).\n"
            f"Layout: Left-to-right modular phase cards numbered 1 to {len(plan.items)} with bold milestone badges "
            f"and clear bulleted sub-items inside each card. Keep all text large, legible, and exact:\n\n"
            f"Deliverables & Sub-Workstreams:\n{rows_block}\n\n"
            f"Visual rules: Exact spelling of every deliverable title, duration, and deadline; "
            f"balanced grid alignment; high-DPI flat vector presentation style; no distorted text or watermarks."
        )

    is_compact = visual.role == "timeline_overview"
    rows_block = "\n".join(_format_gantt_row(item, plan.axis_unit) for item in plan.items)
    detail_line = (
        "Show brief inline deliverable tags beside each bar."
        if is_compact
        else "Keep bar labels concise and reserve nested bullet lists for the companion breakdown diagram."
    )
    return (
        f"Create a clean, executive landscape 16:9 Gantt chart and milestone timeline diagram titled "
        f"\"{visual.title} — {project}\".\n"
        f"Timeline Axis: Horizontal axis labeled in {plan.axis_label} from 0 to {_format_num(plan.total_span)} "
        f"(overall span: {total_label}), placed on a crisp white background matching a corporate Word report palette "
        f"(deep navy #1B365D bars and headers, teal/blue #2E5B9A milestone markers, soft slate #F4F7FA grid bands, dark charcoal #111827 labels).\n"
        f"Layout: Horizontal timeline bars aligned strictly to their start/end coordinates, diamond milestone pins "
        f"at each deadline, duration pills inside/beside bars, and subtle vertical gridlines. {detail_line}\n\n"
        f"Exact Schedule Data (preserve verbatim):\n{rows_block}\n\n"
        f"Visual rules: Flat publication-grade infographic style; exact spelling and numbers for every row; "
        f"clear contrast and zero overlapping text."
    )


def _prompt_preserves_plan_labels(candidate: str, plan: TimelineVisualPlan) -> bool:
    """Verify an LLM-refined prompt did not drop any core deliverable title or milestone."""
    norm_cand = re.sub(r"\s+", " ", (candidate or "").casefold())
    if len(norm_cand) < 80:
        return False
    for item in plan.items:
        head_tokens = [tok for tok in re.findall(r"[a-z0-9]+", item.title.casefold()) if len(tok) >= 4]
        if head_tokens and not any(tok in norm_cand for tok in head_tokens[:3]):
            return False
        if item.deadline_label != "Not specified":
            dl_tokens = re.findall(r"[a-z0-9]+", item.deadline_label.casefold())
            if dl_tokens and not all(tok in norm_cand for tok in dl_tokens):
                return False
    return True


def _refine_prompt_with_ollama(
    base_prompt: str,
    plan: TimelineVisualPlan,
    host: str | None = None,
    model: str | None = None,
    timeout: float = 30.0,
) -> str:
    """Optionally polish styling cues via local Ollama while enforcing verbatim schedule preservation."""
    target_host = host or CONFIG.ollama_host
    target_model = model or CONFIG.ollama_model
    try:
        client = Client(host=target_host, timeout=min(timeout, 45.0))
        response = client.chat(
            model=target_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You refine visual diagram prompts for image/chart generation. "
                        "Keep EVERY deliverable title, duration, milestone, and numeric coordinate EXACTLY verbatim. "
                        "Only improve clarity and visual layout phrasing in 1 concise prompt."
                    ),
                },
                {"role": "user", "content": base_prompt},
            ],
            options={"temperature": 0.1, "num_predict": 700},
        )
        refined = (
            getattr(getattr(response, "message", None), "content", None)
            or (response.get("message", {}).get("content", "") if isinstance(response, dict) else "")
        ).strip()
        if refined and _prompt_preserves_plan_labels(refined, plan):
            return refined
    except Exception as exc:
        logger.debug("Using deterministic timeline prompt (Ollama polish skipped: %s)", exc)
    return base_prompt


def build_timeline_prompts(
    plan: TimelineVisualPlan,
    use_ollama_polish: bool = False,
    ollama_host: str | None = None,
    ollama_model: str | None = None,
) -> list[TimelinePromptSpec]:
    """Generate dynamic image/diagram prompts for each visual in a TimelineVisualPlan."""
    specs: list[TimelinePromptSpec] = []
    for visual in plan.visuals:
        prompt_text = _build_deterministic_prompt(plan, visual)
        if use_ollama_polish:
            prompt_text = _refine_prompt_with_ollama(
                prompt_text,
                plan=plan,
                host=ollama_host,
                model=ollama_model,
            )
        specs.append(
            TimelinePromptSpec(
                visual_id=visual.visual_id,
                role=visual.role,
                title=visual.title,
                caption=visual.caption,
                prompt_text=prompt_text,
                rationale=visual.rationale,
            )
        )
    return specs

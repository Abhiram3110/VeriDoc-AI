"""Dynamic timeline parser and adaptive multi-visual planner for generated .docx reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
import re

from docx import Document
from docx.table import Table

from src.schemas import ProjectReport, TimelineItem


_MILESTONE_UNIT_RE = re.compile(
    r"\b(day|week|month|quarter)\s+(\d+)\b",
    re.IGNORECASE,
)
_DURATION_NUM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:calendar\s+)?(day|days|week|weeks|month|months|quarter|quarters|year|years)\b",
    re.IGNORECASE,
)
_UNIT_NORMALIZE = {
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "quarter": "quarter",
    "quarters": "quarter",
    "year": "year",
    "years": "year",
}
_UNIT_PLURAL = {
    "day": "Days",
    "week": "Weeks",
    "month": "Months",
    "quarter": "Quarters",
    "year": "Years",
    "step": "Deliverable Steps",
}


@dataclass
class PlannedTimelineItem:
    """Normalized deliverable row parsed from a report or generated .docx timeline table."""

    index: int
    code: str
    title: str
    raw_activity: str
    sub_items: list[str] = field(default_factory=list)
    duration_label: str = "Not specified"
    deadline_label: str = "Not specified"
    unit: str = "step"
    start_value: float = 0.0
    end_value: float = 1.0


@dataclass
class PlannedVisual:
    """Single planned timeline visual image specification."""

    visual_id: str
    role: str  # "timeline_overview" | "gantt_roadmap" | "deliverable_breakdown"
    title: str
    caption: str
    rationale: str


@dataclass
class TimelineVisualPlan:
    """Complete dynamic visual generation plan derived from a TOR implementation schedule."""

    project_name: str
    axis_unit: str
    axis_label: str
    total_span: float
    items: list[PlannedTimelineItem]
    visuals: list[PlannedVisual]

    def to_dict(self) -> dict:
        """Serialize the visual plan to JSON-friendly dictionary data."""
        return {
            "project_name": self.project_name,
            "axis_unit": self.axis_unit,
            "axis_label": self.axis_label,
            "total_span": self.total_span,
            "items": [asdict(item) for item in self.items],
            "visuals": [asdict(vis) for vis in self.visuals],
        }


def _split_activity_and_subitems(raw_activity: str) -> tuple[str, str, list[str]]:
    """Split an activity label into (code, concise_title, sub_items)."""
    cleaned = re.sub(r"\s+", " ", (raw_activity or "").strip())
    if not cleaned:
        return "", "Not specified", []

    parts = [p.strip(" •-;\t") for p in re.split(r"\s*[•\n]+\s*", cleaned) if p.strip(" •-;\t")]
    head = parts[0] if parts else cleaned
    sub_items = parts[1:] if len(parts) > 1 else []

    code = ""
    code_match = re.match(r"^([A-Z]{1,4}-\d+)\s*[:\-–]\s*(.+)$", head, re.IGNORECASE)
    if code_match:
        code = code_match.group(1).upper()
        title = code_match.group(2).strip()
    else:
        title = head
    return code, title, sub_items


def _parse_duration_pair(duration: str) -> tuple[float | None, str | None]:
    """Extract numeric magnitude and singular unit from a duration label."""
    match = _DURATION_NUM_RE.search(duration or "")
    if not match:
        return None, None
    val = float(match.group(1))
    unit = _UNIT_NORMALIZE.get(match.group(2).casefold())
    if unit == "year":
        return val * 12.0, "month"
    return val, unit


def _parse_milestone_pair(deadline: str) -> tuple[float | None, str | None]:
    """Extract numeric coordinate and singular unit from a deadline string like 'Month 3' or 'Day 14'."""
    match = _MILESTONE_UNIT_RE.search(deadline or "")
    if match:
        unit = _UNIT_NORMALIZE.get(match.group(1).casefold())
        return float(match.group(2)), unit
    dur_val, dur_unit = _parse_duration_pair(deadline)
    if dur_val is not None and "within" in (deadline or "").casefold():
        return dur_val, dur_unit
    return None, None


def _iter_body_blocks(doc: Document):
    """Yield Paragraph or Table wrappers in exact document body sequence."""
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            for p in doc.paragraphs:
                if p._p is child:
                    yield ("p", p)
                    break
        elif child.tag.endswith("}tbl"):
            for t in doc.tables:
                if t._tbl is child:
                    yield ("tbl", t)
                    break


def extract_timeline_from_docx(docx_data: bytes | BytesIO | str | Path) -> tuple[str, list[TimelineItem]]:
    """Read project title and Implementation Timeline rows directly from a generated .docx document."""
    if isinstance(docx_data, (str, Path)):
        doc = Document(str(docx_data))
    elif isinstance(docx_data, (bytes, bytearray)):
        doc = Document(BytesIO(docx_data))
    else:
        docx_data.seek(0)
        doc = Document(docx_data)

    project_name = "Project Summary"
    for p in doc.paragraphs:
        if p.text.strip():
            project_name = p.text.strip()
            break

    target_table: Table | None = None
    saw_timeline_heading = False
    for kind, block in _iter_body_blocks(doc):
        if kind == "p":
            txt = block.text.strip().casefold()
            if txt == "implementation timeline":
                saw_timeline_heading = True
            elif saw_timeline_heading and block.style and "heading" in (block.style.name or "").casefold():
                break
        elif kind == "tbl" and (saw_timeline_heading or target_table is None):
            target_table = block
            if saw_timeline_heading:
                break

    if target_table is None or len(target_table.rows) < 2:
        return project_name, []

    headers = [cell.text.strip().casefold() for cell in target_table.rows[0].cells]
    act_idx = next((i for i, h in enumerate(headers) if "activity" in h or "deliverable" in h), 1 if len(headers) >= 2 else 0)
    dur_idx = next((i for i, h in enumerate(headers) if "duration" in h), 2 if len(headers) >= 3 else -1)
    dl_idx = next((i for i, h in enumerate(headers) if "deadline" in h or "timeline" in h), 3 if len(headers) >= 4 else -1)

    items: list[TimelineItem] = []
    for row in target_table.rows[1:]:
        cells = [re.sub(r"\s+", " ", c.text).strip() for c in row.cells]
        if act_idx >= len(cells):
            continue
        activity = cells[act_idx]
        duration = cells[dur_idx] if 0 <= dur_idx < len(cells) and cells[dur_idx] else "Not specified"
        deadline = cells[dl_idx] if 0 <= dl_idx < len(cells) and cells[dl_idx] else "Not specified"
        if (
            not activity
            or activity.casefold() == "not specified"
            and duration.casefold() == "not specified"
            and deadline.casefold() == "not specified"
        ):
            continue
        items.append(
            TimelineItem(
                activity=activity,
                duration=duration,
                deadline=deadline,
                source_page=1,
                evidence=f"| {activity} | {duration} | {deadline} |",
            )
        )
    return project_name, items


def _assign_temporal_coordinates(raw_items: list[TimelineItem]) -> tuple[str, float, list[PlannedTimelineItem]]:
    """Compute consistent horizontal Gantt start/end coordinates for parsed timeline items."""
    parsed_entries = []
    unit_counts: dict[str, int] = {}

    for idx, item in enumerate(raw_items, start=1):
        code, title, sub_items = _split_activity_and_subitems(item.activity)
        dur_val, dur_unit = _parse_duration_pair(item.duration)
        end_val, end_unit = _parse_milestone_pair(item.deadline)

        row_unit = end_unit or dur_unit
        if row_unit:
            unit_counts[row_unit] = unit_counts.get(row_unit, 0) + 1

        parsed_entries.append(
            {
                "index": idx,
                "code": code,
                "title": title,
                "raw_activity": re.sub(r"\s+", " ", (item.activity or "").strip()),
                "sub_items": sub_items,
                "duration_label": (item.duration or "Not specified").strip(),
                "deadline_label": (item.deadline or "Not specified").strip(),
                "dur_val": dur_val,
                "dur_unit": dur_unit,
                "end_val": end_val,
                "end_unit": end_unit,
            }
        )

    dominant_unit = max(unit_counts, key=unit_counts.get) if unit_counts else "step"

    def _convert(value: float | None, unit: str | None) -> float | None:
        if value is None or unit is None:
            return None
        if unit == dominant_unit:
            return value
        # Reasonable cross-unit conversion when mixed units appear on the same TOR.
        to_days = {"day": 1.0, "week": 7.0, "month": 30.0, "quarter": 90.0}
        if unit in to_days and dominant_unit in to_days:
            return round((value * to_days[unit]) / to_days[dominant_unit], 2)
        return None

    planned: list[PlannedTimelineItem] = []
    cursor = 0.0
    max_end = 0.0

    for idx_zero, entry in enumerate(parsed_entries):
        dur_norm = _convert(entry["dur_val"], entry["dur_unit"])
        end_norm = _convert(entry["end_val"], entry["end_unit"])

        if dominant_unit == "step" or (dur_norm is None and end_norm is None):
            start_v = float(idx_zero)
            end_v = float(idx_zero + 1)
        elif end_norm is not None and dur_norm is not None:
            end_v = max(0.25, end_norm)
            start_v = max(0.0, end_v - max(0.1, dur_norm))
        elif end_norm is not None:
            start_v = cursor if end_norm > cursor else max(0.0, end_norm - 1.0)
            end_v = max(start_v + 0.2, end_norm)
        else:
            start_v = cursor
            end_v = cursor + max(0.2, dur_norm or 1.0)

        cursor = max(cursor, end_v)
        max_end = max(max_end, end_v)

        planned.append(
            PlannedTimelineItem(
                index=entry["index"],
                code=entry["code"],
                title=entry["title"],
                raw_activity=entry["raw_activity"],
                sub_items=entry["sub_items"],
                duration_label=entry["duration_label"],
                deadline_label=entry["deadline_label"],
                unit=dominant_unit,
                start_value=round(start_v, 2),
                end_value=round(end_v, 2),
            )
        )

    total_span = max(max_end, float(len(planned) or 1))
    return dominant_unit, total_span, planned


def plan_timeline_visuals(
    report: ProjectReport | None = None,
    docx_data: bytes | BytesIO | str | Path | None = None,
    visual_count_mode: str = "auto",  # "auto" | "single" | "dual"
) -> TimelineVisualPlan:
    """Analyze a report or .docx Implementation Timeline table and plan 1 or 2 suitable visuals."""
    if docx_data is not None:
        docx_name, docx_items = extract_timeline_from_docx(docx_data)
        project_name = report.project_name if report and report.project_name != "Not specified" else docx_name
        raw_items = docx_items or (report.implementation_timeline if report else [])
    elif report is not None:
        project_name = report.project_name or "Project Summary"
        raw_items = list(report.implementation_timeline)
    else:
        raise ValueError("Provide either a ProjectReport or generated .docx bytes/path.")

    valid_items = [
        item
        for item in raw_items
        if item.activity
        and not (
            item.activity.strip().casefold() == "not specified"
            and item.duration.strip().casefold() == "not specified"
            and item.deadline.strip().casefold() == "not specified"
        )
    ]

    if not valid_items:
        return TimelineVisualPlan(
            project_name=project_name,
            axis_unit="step",
            axis_label="Timeline",
            total_span=1.0,
            items=[],
            visuals=[],
        )

    dominant_unit, total_span, planned_items = _assign_temporal_coordinates(valid_items)
    axis_label = _UNIT_PLURAL.get(dominant_unit, "Timeline")

    total_sub_items = sum(len(item.sub_items) for item in planned_items)
    long_labels = sum(1 for item in planned_items if len(item.raw_activity) > 90)
    needs_dual = len(planned_items) > 6 or total_sub_items > 4 or long_labels > 0

    mode = (visual_count_mode or "auto").casefold()
    use_dual = mode == "dual" or (mode == "auto" and needs_dual)

    if use_dual:
        second_title = (
            "Deliverables & Sub-Workstream Breakdown"
            if total_sub_items > 0
            else "Deliverable Acceptance & Milestone Summary"
        )
        second_caption = (
            f"Figure 2: {second_title}"
        )
        visuals = [
            PlannedVisual(
                visual_id="timeline_gantt",
                role="gantt_roadmap",
                title="Implementation Timeline & Phase Gantt Roadmap",
                caption="Figure 1: Implementation Timeline & Phase Gantt Roadmap",
                rationale=(
                    f"Split macro schedule into a dedicated Gantt chart ({len(planned_items)} deliverables, "
                    f"{total_sub_items} sub-items) so milestone bars and labels remain clear."
                ),
            ),
            PlannedVisual(
                visual_id="deliverable_breakdown",
                role="deliverable_breakdown",
                title=second_title,
                caption=second_caption,
                rationale=(
                    "Provides a structured breakdown card view of sub-deliverables and milestone targets "
                    "without crowding the Gantt bars."
                ),
            ),
        ]
    else:
        visuals = [
            PlannedVisual(
                visual_id="timeline_overview",
                role="timeline_overview",
                title="Implementation Timeline & Deliverable Roadmap",
                caption="Figure 1: Implementation Timeline & Deliverable Roadmap",
                rationale=(
                    f"Compact timeline ({len(planned_items)} deliverables, {total_sub_items} sub-items) fits "
                    "cleanly into one unified executive Gantt roadmap."
                ),
            )
        ]

    return TimelineVisualPlan(
        project_name=project_name,
        axis_unit=dominant_unit,
        axis_label=axis_label,
        total_span=total_span,
        items=planned_items,
        visuals=visuals,
    )

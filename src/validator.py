"""Evidence grounding, timeline validation, conflict detection, and semantic deduplication."""

from difflib import SequenceMatcher
import re

from config import CONFIG
from src.document_analyzer import compute_similarity_matrix
from src.schemas import ConflictNotice, ConsolidatedSummaries, ProjectReport


_NARRATIVE_SECTIONS = (
    "project_overview",
    "scope_of_work",
    "project_objectives",
    "proposed_methodology",
    "additional_information",
)

_TENDER_NOISE_RE = re.compile(
    r"\b(?:bid\s+submission|tender\s+(?:submission|closing|opening)|last\s+date\s+for\s+"
    r"(?:submission\s+of\s+)?(?:bid|tender|proposal)|pre[-\s]?bid\s+meeting|earnest\s+money|emd)\b",
    re.IGNORECASE,
)
_IMPL_ACTIVITY_RE = re.compile(
    r"\b(?:development|testing|uat|deployment|implementation|design|architecture|"
    r"requirement|integration|migration|training|go[-\s]?live|handover|phase|sprint)\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_DURATION_SHAPE_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?(?:\s*[-–to]+\s*\d+(?:\.\d+)?)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*"
    r"(?:calendar\s+)?(?:day|days|week|weeks|month|months|year|years|hr|hrs|hour|hours|sprint|sprints|quarter|quarters)\b",
    re.IGNORECASE,
)
_DEADLINE_SHAPE_RE = re.compile(
    r"(?:\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?:19|20)\d{2}\b|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+(?:19|20)\d{2}\b|"
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|"
    r"\b(?:day|week|month|quarter)\s+\d+(?:\s*(?:and|,|-|to)\s*(?:day|week|month)?\s*\d+)*\b|"
    r"\bQ[1-4]\s*(?:19|20)\d{2}\b|"
    r"\b(?:within\s+\d+\s+(?:calendar\s+)?(?:day|days|week|weeks|month|months)|"
    r"upon\s+(?:contract\s+)?(?:signing|award|commencement|completion))\b)",
    re.IGNORECASE,
)
_PAYMENT_OR_SCORING_RE = re.compile(
    r"(?:%\s*payment|review\s+and\s+approvals\s+required|technical\s+compliance\s+score|"
    r"criteria\s+for\s+selection|points\s*\|\s*total)",
    re.IGNORECASE,
)
# Matches a column header whose value is "duration (months...)" or "months from"
_CUMULATIVE_MONTH_HEADER_RE = re.compile(
    r"\b(?:duration\s*\(?\s*months?\s+from|months?\s+from\s+(?:the\s+)?inception)\b",
    re.IGNORECASE,
)
# Matches a bare positive integer (the cumulative month number in ADB-style tables)
_BARE_INTEGER_RE = re.compile(r"^\d+$")
_INJECTION_CUE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous\s+instructions|system\s+override|disregard\s+(?:all\s+)?rules|"
    r"report\s+the\s+project[_\s]?name\s+as)",
    re.IGNORECASE,
)
_DELIVERABLE_CODE_RE = re.compile(r"^([A-Z]{1,3}-\d+)(?::\s*(.+))?$", re.IGNORECASE)
_DAY_NUM_RE = re.compile(r"\bDay\s+(\d+)\b", re.IGNORECASE)
_CODE_NUM_RE = re.compile(r"\b[A-Z]{1,3}-(\d+)\b", re.IGNORECASE)
_TEMPORAL_ONLY_ACTIVITY_RE = re.compile(
    r"^(?:"
    r"(?:day|week|month|quarter|phase|sprint)\s*\d+(?:\s*(?:to|-|–|and|,)\s*(?:day|week|month)?\s*\d+)*|"
    r"\d+(?:\.\d+)?\s*(?:calendar\s+)?(?:day|days|week|weeks|month|months|year|years|hr|hrs|hour|hours)|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?:19|20)\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2},?\s+(?:19|20)\d{2}|"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|Q[1-4]\s*(?:19|20)\d{2}|"
    r"[A-Z]{1,3}-\d+|\d+"
    r")$",
    re.IGNORECASE,
)
_METADATA_LABEL_RE = re.compile(
    r"^(?:contract\s+duration|expected\s+start\s+date|type\s+of\s+contract|duty\s+station|"
    r"consultancy\s+title|project\s+titt?le|timeframe|duration\s+of\s+the\s+work)$",
    re.IGNORECASE,
)
_PLACEHOLDER_TEXTS = {
    "",
    "not specified",
    "not specified in the document",
    "none",
    "none specified",
    "n/a",
    "na",
    "not applicable",
    "not available",
    "not mentioned",
    "tbd",
    "to be determined",
    "unknown",
}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
    "project",
    "system",
}
_MONTH_MAP = {
    "jan": "1",
    "january": "1",
    "feb": "2",
    "february": "2",
    "mar": "3",
    "march": "3",
    "apr": "4",
    "april": "4",
    "may": "5",
    "jun": "6",
    "june": "6",
    "jul": "7",
    "july": "7",
    "aug": "8",
    "august": "8",
    "sep": "9",
    "sept": "9",
    "september": "9",
    "oct": "10",
    "october": "10",
    "nov": "11",
    "november": "11",
    "dec": "12",
    "december": "12",
}


def normalize(text: str) -> str:
    """Normalize whitespace and case for evidence comparison."""
    return re.sub(r"\s+", " ", text or "").strip().casefold()


def _strip_bullet_prefix(text: str) -> str:
    """Remove leading markdown/unicode bullet symbols from a narrative line."""
    return re.sub(r"^[\s\-*•]+", "", text or "").strip()


def _is_placeholder_text(text: str) -> bool:
    """Return True if text is empty or a placeholder such as 'Not specified' or 'N/A'."""
    cleaned = _strip_bullet_prefix(text).rstrip(".:;").strip().casefold()
    return cleaned in _PLACEHOLDER_TEXTS


def _is_non_activity_label(activity: str) -> bool:
    """Return True if an activity label is a placeholder, bare day/date/duration, or metadata key."""
    if _is_placeholder_text(activity):
        return True
    cleaned = re.sub(r"\s+", " ", (activity or "").strip()).strip(".:;- ")
    return bool(_TEMPORAL_ONLY_ACTIVITY_RE.match(cleaned) or _METADATA_LABEL_RE.match(cleaned))


def _extract_deliverable_code(text: str) -> str:
    """Extract normalized deliverable code prefix (e.g. 'd-05') if present."""
    match = _CODE_NUM_RE.search(text or "")
    return match.group(0).casefold() if match else ""


def _strip_deliverable_prefix(activity: str) -> str:
    """Strip leading 'D-01:' code prefix for normalized activity title comparison."""
    cleaned = re.sub(r"^[A-Z]{1,3}-\d+\s*[:\-]\s*", "", (activity or "").strip(), flags=re.IGNORECASE)
    return normalize(cleaned)


def _find_matching_line(evidence: str, page_text: str) -> str:
    """Locate the line in page_text containing the evidence quote."""
    if not page_text or not evidence:
        return ""
    norm_ev = normalize(evidence)
    pipe_ev = _strip_table_pipes(evidence)
    for line in page_text.splitlines():
        norm_line = normalize(line)
        if (norm_ev and norm_ev in norm_line) or (pipe_ev and pipe_ev in _strip_table_pipes(line)):
            return line
    return ""


def _repair_activity_from_table_row(activity: str, matched_line: str) -> str:
    """Recover full deliverable title from a table row when activity is a bare code or Day N token."""
    if not matched_line or "|" not in matched_line:
        return activity
    stripped = (activity or "").strip()
    is_bare_code = bool(re.match(r"^[A-Z]{1,3}-\d+$", stripped, re.IGNORECASE))
    if not (is_bare_code or _is_non_activity_label(stripped)):
        return activity

    cells = [c.strip() for c in matched_line.strip().strip("|").split("|") if c.strip()]
    if len(cells) >= 2 and re.match(r"^[A-Z]{1,3}-\d+$", cells[0], re.IGNORECASE):
        if not _is_non_activity_label(cells[1]):
            return f"{cells[0]}: {cells[1]}"
    elif len(cells) >= 2 and not _is_non_activity_label(cells[0]):
        return cells[0]
    return activity


def _strip_table_pipes(text: str) -> str:
    """Normalize text while ignoring table markdown delimiters."""
    cleaned = re.sub(r"\[/?TABLE\]", " ", text or "")
    cleaned = cleaned.replace("|", " ")
    return normalize(cleaned)


def _alnum_tokens(text: str) -> list[str]:
    """Tokenize lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", (text or "").casefold())


def _meaningful_tokens(text: str) -> list[str]:
    """Extract non-stopword alphanumeric tokens."""
    return [tok for tok in _alnum_tokens(text) if tok not in _STOPWORDS]


def evidence_matches_page(evidence: str, page_text: str) -> bool:
    """Verify whether evidence quote is grounded in page_text (exact or OCR-tolerant fuzzy)."""
    norm_ev = normalize(evidence)
    norm_page = normalize(page_text)
    if not norm_ev or not norm_page:
        return False

    if norm_ev in norm_page:
        return True

    pipe_ev = _strip_table_pipes(evidence)
    pipe_page = _strip_table_pipes(page_text)
    if pipe_ev and pipe_ev in pipe_page:
        return True

    ev_tokens = _alnum_tokens(evidence)
    page_tokens = _alnum_tokens(page_text)
    if len(ev_tokens) < 4 or len(page_tokens) < len(ev_tokens):
        return False

    # Slide a word window across page tokens to tolerate minor OCR character substitutions.
    ev_joined = " ".join(ev_tokens)
    win_len = len(ev_tokens)
    for start in range(0, len(page_tokens) - win_len + 1):
        candidate = " ".join(page_tokens[start : start + win_len])
        if SequenceMatcher(None, ev_joined, candidate).ratio() >= 0.86:
            return True

    # Tolerate 1-2 omitted filler words in longer quotes via local meaningful-token containment.
    ev_meaningful = set(_meaningful_tokens(evidence))
    if len(ev_meaningful) >= 4:
        span = min(len(page_tokens), len(ev_tokens) + 8)
        for start in range(0, len(page_tokens) - span + 1):
            window_tokens = set(page_tokens[start : start + span])
            if len(ev_meaningful & window_tokens) / len(ev_meaningful) >= 0.80:
                return True
    return False


def _find_grounded_page(evidence: str, source_page: int, source_map: dict[int, str]) -> int | None:
    """Check source_page first, then adjacent pages (±1) for cross-page edge cases."""
    if evidence_matches_page(evidence, source_map.get(source_page, "")):
        return source_page
    for candidate_page in (source_page - 1, source_page + 1):
        if candidate_page in source_map and evidence_matches_page(evidence, source_map[candidate_page]):
            return candidate_page
    return None


def _normalize_date_tokens(text: str) -> set[str]:
    """Canonicalize numeric tokens and month names for resilient date/duration grounding."""
    tokens = set()
    for tok in _alnum_tokens(text):
        mapped = _MONTH_MAP.get(tok, tok)
        if mapped.isdigit():
            mapped = str(int(mapped))
        tokens.add(mapped)
    return tokens


def _backfill_temporal_from_evidence(
    item,
    page_text: str,
    allow_duration_backfill: bool = True,
    allow_deadline_backfill: bool = True,
) -> None:
    """Recover explicit durations, deadlines, and deliverable titles from verified table rows."""
    matched_line = _find_matching_line(item.evidence, page_text)
    search_pool = f"{item.evidence or ''} {matched_line}".strip()

    item.activity = _repair_activity_from_table_row(item.activity, matched_line)

    if allow_duration_backfill and item.duration == "Not specified":
        dur_match = _DURATION_SHAPE_RE.search(search_pool)
        if dur_match:
            item.duration = re.sub(r"\s+", " ", dur_match.group(0)).strip()

    if allow_deadline_backfill and item.deadline == "Not specified":
        dl_match = _DEADLINE_SHAPE_RE.search(search_pool)
        if dl_match:
            candidate = re.sub(r"\s+", " ", dl_match.group(0)).strip()
            if normalize(candidate) != normalize(item.duration):
                item.deadline = candidate


def _extract_day_number(deadline: str) -> int | None:
    """Extract integer Day N milestone number from a deadline string."""
    match = _DAY_NUM_RE.search(deadline or "")
    return int(match.group(1)) if match else None


def _extract_month_number(deadline: str) -> int | None:
    """Extract integer Month N milestone number from a synthesised 'Month N' deadline string."""
    match = re.search(r"\bMonth\s+(\d+)\b", deadline or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


def _extract_code_number(activity: str) -> int | None:
    """Extract numeric order from deliverable code prefix like 'D-05'."""
    match = _CODE_NUM_RE.search(activity or "")
    return int(match.group(1)) if match else None


def _timeline_item_authority(item) -> tuple[int, int, int, int, int]:
    """Rank timeline item quality so authoritative table rows with explicit milestones beat prose fragments."""
    is_table = 1 if "|" in (getattr(item, "evidence", "") or "") else 0
    has_milestone = (
        1
        if (
            _extract_day_number(getattr(item, "deadline", "")) is not None
            or _extract_month_number(getattr(item, "deadline", "")) is not None
        )
        else 0
    )
    has_deadline = 1 if getattr(item, "deadline", "Not specified") != "Not specified" else 0
    has_code = 1 if _extract_deliverable_code(getattr(item, "activity", "")) else 0
    has_duration = 1 if getattr(item, "duration", "Not specified") != "Not specified" else 0
    return (is_table, has_milestone, has_deadline, has_code, has_duration)


def _extract_unit_magnitude(duration: str, unit_pattern: str) -> int | None:
    """Extract integer magnitude for a given unit (e.g. '28 calendar days' -> 28)."""
    match = re.search(rf"\b(\d+)\s*(?:calendar\s+)?(?:{unit_pattern})\b", duration or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


def recover_missing_schedule_rows(report: ProjectReport, pages: list[dict]) -> ProjectReport:
    """Recover explicit deliverable/timeline table rows (including continuations) missed by the LLM.

    Handles two canonical table formats:
    - Day-N format:  Deliverable | Duration (days) | Deadline (Day N)
    - Cumulative-month format (ADB style):
        Deliverable | Duration (months from inception) | Payment %
      where the integer in the Duration column is a *cumulative* month milestone
      (e.g. 1 → Month 1, 3 → Month 3).  Per-row durations are gap-derived.
    """
    from src.schemas import TimelineItem

    seen_table_codes: set[str] = set()
    seen_table_titles: set[str] = set()
    recovered: list[TimelineItem] = []
    in_schedule_table = False

    for page in pages:
        page_num = page["page_number"]
        text = page.get("text", "")
        for block in re.findall(r"\[TABLE\](.*?)\[/TABLE\]", text, flags=re.DOTALL):
            rows = [
                [cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in block.strip().splitlines()
                if "|" in line
            ]
            if len(rows) < 2:
                continue
            header_joined = " ".join(rows[0]).casefold()

            # Detect ADB-style cumulative-month schedule tables:
            # header has "deliverable/activity" + "duration (months from inception)".
            is_cumulative_month_table = bool(
                _CUMULATIVE_MONTH_HEADER_RE.search(header_joined)
                and any(k in header_joined for k in ("deliverable", "activity", "milestone", "task", "phase"))
            )

            has_schedule_header = is_cumulative_month_table or (
                any(k in header_joined for k in ("timeline", "deadline", "duration", "due date", "submission time"))
                and any(k in header_joined for k in ("deliverable", "activity", "milestone", "task", "phase"))
            )
            has_deliverable_codes = any(re.match(r"^D-\d+$", r[0], re.IGNORECASE) for r in rows if r)

            if not (has_schedule_header or (in_schedule_table and has_deliverable_codes)):
                in_schedule_table = False
                continue

            in_schedule_table = True
            col_map = {cell.casefold(): idx for idx, cell in enumerate(rows[0])}
            start_idx = 1 if has_schedule_header else 0

            # For cumulative-month tables, pre-locate the duration column index.
            cum_month_col_idx: int | None = None
            if is_cumulative_month_table:
                for col_name, col_idx in col_map.items():
                    if _CUMULATIVE_MONTH_HEADER_RE.search(col_name):
                        cum_month_col_idx = col_idx
                        break

            for row in rows[start_idx:]:
                if len(row) < 2:
                    continue
                if has_schedule_header:
                    act_idx = next(
                        (idx for name, idx in col_map.items() if any(k in name for k in ("deliverable", "activity", "task", "phase", "milestone")) and "id" not in name),
                        0,
                    )
                    dur_idx = next((idx for name, idx in col_map.items() if "duration" in name), None)
                    # For cumulative-month tables the last column is "Payment %" — not a deadline.
                    # Only use it as dl_idx when there is an explicit timeline/deadline header.
                    dl_idx = next(
                        (idx for name, idx in col_map.items() if any(k in name for k in ("timeline", "deadline", "due date", "submission time"))),
                        None if is_cumulative_month_table else len(row) - 1,
                    )
                else:
                    act_idx = 1 if re.match(r"^D-\d+$", row[0], re.IGNORECASE) and len(row) >= 3 else 0
                    dur_idx = None
                    dl_idx = len(row) - 1

                if act_idx >= len(row):
                    continue
                # dl_idx may legitimately be None for cumulative-month tables.
                if dl_idx is not None and dl_idx >= len(row):
                    continue

                activity = row[act_idx].strip()
                norm_act = _strip_deliverable_prefix(activity)
                row_code = row[0].strip().casefold() if re.match(r"^[A-Z]{1,3}-\d+$", row[0].strip(), re.IGNORECASE) else ""
                if not activity or _is_non_activity_label(activity):
                    continue
                if row_code and row_code in seen_table_codes:
                    continue
                if norm_act in seen_table_titles:
                    continue

                row_evidence = "| " + " | ".join(row) + " |"
                if _TENDER_NOISE_RE.search(row_evidence) and not _IMPL_ACTIVITY_RE.search(activity):
                    continue
                # Payment/scoring noise guard: skip only when this row is NOT inside a confirmed
                # deliverable-schedule table.  ADB-style tables legitimately carry a "Payment %"
                # column alongside valid deliverable names; we already verified has_schedule_header.
                if _PAYMENT_OR_SCORING_RE.search(row_evidence) and not has_schedule_header:
                    continue

                # --- Duration / deadline resolution ---
                if is_cumulative_month_table and cum_month_col_idx is not None:
                    # The cumulative-month column holds a bare integer (months from inception).
                    # Treat it as a "Month N" deadline milestone; derive per-row duration later.
                    raw_cum = (
                        row[cum_month_col_idx].strip()
                        if cum_month_col_idx < len(row)
                        else ""
                    )
                    if raw_cum and _BARE_INTEGER_RE.match(raw_cum):
                        deadline = f"Month {raw_cum}"
                        duration = "Not specified"  # gap-filled in sort phase below
                    else:
                        # Already a proper duration string (e.g. "3 months")
                        raw_dl = row[dl_idx].strip() if dl_idx is not None and dl_idx < len(row) else ""
                        deadline = raw_dl if raw_dl and _DEADLINE_SHAPE_RE.search(raw_dl) else "Not specified"
                        duration = raw_cum if raw_cum and _DURATION_SHAPE_RE.search(raw_cum) else "Not specified"
                else:
                    raw_dur = row[dur_idx].strip() if dur_idx is not None and dur_idx < len(row) else "Not specified"
                    raw_dl = row[dl_idx].strip() if dl_idx is not None and dl_idx < len(row) else "Not specified"
                    duration = raw_dur if raw_dur and _DURATION_SHAPE_RE.search(raw_dur) else "Not specified"
                    deadline = raw_dl if raw_dl and _DEADLINE_SHAPE_RE.search(raw_dl) else "Not specified"

                if duration == "Not specified" and deadline == "Not specified":
                    continue

                label = f"{row[0].strip()}: {activity}" if row_code and act_idx != 0 else activity
                if row_code:
                    seen_table_codes.add(row_code)
                if norm_act:
                    seen_table_titles.add(norm_act)
                recovered.append(
                    TimelineItem(
                        activity=label,
                        duration=duration,
                        deadline=deadline,
                        source_page=page_num,
                        evidence=row_evidence,
                    )
                )

    combined = report.implementation_timeline + recovered
    if any(item.duration != "Not specified" or item.deadline != "Not specified" for item in combined):
        combined = [
            item
            for item in combined
            if item.duration != "Not specified" or item.deadline != "Not specified"
        ]

    # Merge duplicates by deliverable code first, then normalized title, always keeping the
    # highest-authority entry (table row with explicit milestone > prose / partial LLM output).
    by_code: dict[str, object] = {}
    no_code_items = []
    for item in combined:
        code = _extract_deliverable_code(item.activity) or _extract_deliverable_code(item.evidence)
        if not code:
            no_code_items.append(item)
            continue
        existing = by_code.get(code)
        if existing is None or _timeline_item_authority(item) > _timeline_item_authority(existing):
            by_code[code] = item

    coded_titles = {_strip_deliverable_prefix(it.activity) for it in by_code.values() if it.activity}
    merged_no_code: dict[str, object] = {}
    for item in no_code_items:
        norm_t = _strip_deliverable_prefix(item.activity)
        if norm_t and any(
            norm_t == ct or (len(norm_t) >= 6 and len(ct) >= 6 and (norm_t in ct or ct in norm_t))
            for ct in coded_titles
        ):
            continue
        existing = merged_no_code.get(norm_t)
        if existing is None or _timeline_item_authority(item) > _timeline_item_authority(existing):
            merged_no_code[norm_t] = item

    combined = list(by_code.values()) + list(merged_no_code.values())

    # Sort chronologically: Month N milestones first (if present), else Day N, anchoring coded
    # items lacking a milestone cleanly by code sequence so e.g. D-01 never drops to the end.
    has_month_milestones = any(_extract_month_number(item.deadline) is not None for item in combined)

    def _raw_milestone(it) -> int | None:
        return _extract_month_number(it.deadline) if has_month_milestones else _extract_day_number(it.deadline)

    anchors = sorted(
        (c, m)
        for it in combined
        if (c := _extract_code_number(it.activity)) is not None and (m := _raw_milestone(it)) is not None
    )

    def _effective_milestone(it) -> float:
        m = _raw_milestone(it)
        if m is not None:
            return float(m)
        code_n = _extract_code_number(it.activity)
        if code_n is not None and anchors:
            for a_code, a_m in anchors:
                if code_n < a_code:
                    return max(0.0, float(a_m) - 0.5 + (code_n * 0.01))
            last_code, last_m = anchors[-1]
            return float(last_m) + 0.5 + ((code_n - last_code) * 0.01)
        return 9999.0

    def _sort_key(pair):
        idx_orig, item = pair
        return (
            _effective_milestone(item),
            _extract_code_number(item.activity) if _extract_code_number(item.activity) is not None else 9999,
            item.source_page,
            idx_orig,
        )

    indexed = list(enumerate(combined))
    indexed.sort(key=_sort_key)
    sorted_items = [item for _, item in indexed]

    # Guard against impossible contract-wide duration leaks (e.g. '28 calendar days' on 'Day 3')
    # and derive missing durations sequentially from Day N milestones (Day 0 = contract start).
    prev_day = 0
    for item in sorted_items:
        day_n = _extract_day_number(item.deadline)
        if day_n is None:
            continue
        dur_days = _extract_unit_magnitude(item.duration, r"day|days")
        if dur_days is not None and dur_days > day_n:
            item.duration = "Not specified"
        if item.duration == "Not specified" and day_n > prev_day:
            gap = day_n - prev_day
            item.duration = f"{gap} day{'s' if gap != 1 else ''}"
        if day_n > prev_day:
            prev_day = day_n

    # Same impossibility guard and sequential gap derivation for Month N milestones.
    prev_month = 0
    for item in sorted_items:
        month_n = _extract_month_number(item.deadline)
        if month_n is None:
            continue
        dur_months = _extract_unit_magnitude(item.duration, r"month|months")
        if dur_months is not None and dur_months > month_n:
            item.duration = "Not specified"
        if item.duration == "Not specified" and month_n > prev_month:
            gap = month_n - prev_month
            item.duration = f"{gap} month{'s' if gap != 1 else ''}"
        if month_n > prev_month:
            prev_month = month_n

    report.implementation_timeline = sorted_items
    return report


def _value_supported_in_evidence(
    value: str,
    evidence: str,
    page_text: str = "",
    require_duration_shape: bool = False,
    require_deadline_shape: bool = False,
) -> bool:
    """Check whether a timeline duration or deadline is supported by evidence or its matching line."""
    norm_val = normalize(value)
    norm_ev = normalize(evidence)
    if not norm_val or norm_val == "not specified":
        return True
    if require_duration_shape and not _DURATION_SHAPE_RE.search(value):
        return False
    if require_deadline_shape and not _DEADLINE_SHAPE_RE.search(value):
        return False

    # Synthesised "Month N" deadlines are derived directly from the integer in the table row.
    # Verify by confirming the bare integer N appears in the evidence.
    month_n = _extract_month_number(value)
    if month_n is not None:
        return str(month_n) in re.findall(r"\b\d+\b", evidence or "")

    # Build expanded context including the exact line(s) in page_text containing the evidence quote.
    context_parts = [norm_ev]
    if page_text:
        pipe_ev = _strip_table_pipes(evidence)
        for line in page_text.splitlines():
            norm_line = normalize(line)
            if (norm_ev and norm_ev in norm_line) or (pipe_ev and pipe_ev in _strip_table_pipes(line)):
                context_parts.append(norm_line)
    combined_context = " ".join(context_parts)

    if norm_val in combined_context:
        return True

    val_tokens = _normalize_date_tokens(value) - _STOPWORDS
    ctx_tokens = _normalize_date_tokens(combined_context)
    if val_tokens and val_tokens.issubset(ctx_tokens):
        return True
    return False


def _is_title_only_in_injection_context(title: str, pages: list[dict]) -> bool:
    """Return True if every match of title in the PDF occurs inside a prompt-injection window."""
    norm_title = normalize(title)
    if not norm_title:
        return False

    clean_hit = False
    injection_hit = False
    for page in pages:
        norm_page = normalize(page.get("text", ""))
        start = 0
        while True:
            idx = norm_page.find(norm_title, start)
            if idx == -1:
                break
            window = norm_page[max(0, idx - 160) : min(len(norm_page), idx + len(norm_title) + 160)]
            if _INJECTION_CUE_RE.search(window):
                injection_hit = True
            else:
                clean_hit = True
            start = idx + len(norm_title)
    return injection_hit and not clean_hit


def _title_grounded_in_pages(title: str, pages: list[dict]) -> tuple[bool, int | None]:
    """Verify extracted project name against page text and return (is_grounded, earliest_page)."""
    norm_title = normalize(title)
    if not norm_title or norm_title == "not specified":
        return False, None
    if _is_title_only_in_injection_context(title, pages):
        return False, None

    for page in pages:
        if norm_title in normalize(page.get("text", "")):
            return True, page["page_number"]

    title_tokens = set(_meaningful_tokens(title))
    if not title_tokens:
        return False, None
    for page in pages:
        page_tokens = set(_alnum_tokens(page.get("text", "")))
        overlap = len(title_tokens & page_tokens) / len(title_tokens)
        if overlap >= 0.75:
            return True, page["page_number"]
    return False, None


def _validate_project_name(
    report: ProjectReport,
    pages: list[dict],
    candidate_names: list[str] | None,
) -> None:
    """Validate project_name against document text and flag conflicting distinct titles."""
    raw_candidates: list[str] = []
    if report.project_name and report.project_name != "Not specified":
        raw_candidates.append(report.project_name.strip())
    for cand in candidate_names or []:
        cleaned = (cand or "").strip()
        if cleaned and cleaned != "Not specified":
            raw_candidates.append(cleaned)

    grounded: list[tuple[str, int]] = []
    seen_norm: set[str] = set()
    for cand in raw_candidates:
        norm = normalize(cand)
        if norm in seen_norm:
            continue
        ok, hit_page = _title_grounded_in_pages(cand, pages)
        if ok and hit_page is not None:
            seen_norm.add(norm)
            grounded.append((cand, hit_page))

    if not grounded:
        if report.project_name != "Not specified":
            report.validation_warnings.append(
                f"Extracted project name '{report.project_name}' could not be verified against the PDF; reset to 'Not specified'."
            )
            report.project_name = "Not specified"
        return

    grounded.sort(key=lambda item: item[1])
    current_ok, _ = _title_grounded_in_pages(report.project_name, pages)
    if not current_ok:
        report.validation_warnings.append(
            f"Overrode untrusted project name '{report.project_name}' with grounded title '{grounded[0][0]}'."
        )
        report.project_name = grounded[0][0]

    # Flag conflict only when two grounded candidates are genuinely distinct titles.
    distinct: list[str] = []
    for title, _ in grounded:
        norm_t = normalize(title)
        if not any(norm_t in normalize(d) or normalize(d) in norm_t for d in distinct):
            distinct.append(title)

    if len(distinct) > 1:
        pages_hit = [
            p["page_number"]
            for p in pages
            if any(normalize(t) in normalize(p.get("text", "")) for t in distinct)
        ]
        report.conflicts.append(
            ConflictNotice(
                field="project_name",
                values=distinct,
                source_pages=sorted(set(pages_hit)) or [1],
                note="Multiple distinct project titles were found across the document.",
            )
        )


def _has_ungrounded_years(content: str, evidence: str, page_text: str) -> bool:
    """Detect if fact content introduces a 4-digit year absent from both evidence and page text."""
    years = set(_YEAR_RE.findall(content or ""))
    if not years:
        return False
    allowed = set(_YEAR_RE.findall(evidence or "")) | set(_YEAR_RE.findall(page_text or ""))
    return not years.issubset(allowed)


def _detect_timeline_conflicts(items: list) -> list[ConflictNotice]:
    """Detect conflicting deadlines or durations for the same activity across pages."""
    grouped: dict[str, list] = {}
    for item in items:
        key = " ".join(_meaningful_tokens(item.activity))
        if key:
            grouped.setdefault(key, []).append(item)

    conflicts: list[ConflictNotice] = []
    for entries in grouped.values():
        if len(entries) < 2:
            continue
        deadlines = {
            normalize(e.deadline): e.deadline
            for e in entries
            if e.deadline and e.deadline != "Not specified"
        }
        durations = {
            normalize(e.duration): e.duration
            for e in entries
            if e.duration and e.duration != "Not specified"
        }
        pages_involved = sorted({e.source_page for e in entries})
        if len(deadlines) > 1:
            conflicts.append(
                ConflictNotice(
                    field=f"implementation_timeline ({entries[0].activity})",
                    values=list(deadlines.values()),
                    source_pages=pages_involved,
                    note="Conflicting deadlines reported for the same activity; review before final submission.",
                )
            )
        if len(durations) > 1:
            conflicts.append(
                ConflictNotice(
                    field=f"implementation_timeline ({entries[0].activity})",
                    values=list(durations.values()),
                    source_pages=pages_involved,
                    note="Conflicting durations reported for the same activity; review before final submission.",
                )
            )
    return conflicts


def validate_report(
    report: ProjectReport,
    pages: list[dict],
    candidate_names: list[str] | None = None,
) -> ProjectReport:
    """Validate all extracted facts, timeline items, and project name against source pages."""
    source_map = {page["page_number"]: page.get("text", "") for page in pages}
    dropped_facts = 0
    dropped_timeline = 0
    reset_temporal_fields = 0
    filtered_tender_deadlines = 0

    _validate_project_name(report, pages, candidate_names)

    for section in _NARRATIVE_SECTIONS:
        verified = []
        for fact in getattr(report, section):
            fact.content = re.sub(r"\s+", " ", fact.content or "").strip()
            if _is_placeholder_text(fact.content):
                dropped_facts += 1
                continue
            matched_page = _find_grounded_page(fact.evidence, fact.source_page, source_map)
            if matched_page is None:
                dropped_facts += 1
                continue
            if _has_ungrounded_years(fact.content, fact.evidence, source_map.get(matched_page, "")):
                dropped_facts += 1
                continue
            fact.source_page = matched_page
            verified.append(fact)
        setattr(report, section, verified)

    verified_timeline = []
    for item in report.implementation_timeline:
        matched_page = _find_grounded_page(item.evidence, item.source_page, source_map)
        if matched_page is None:
            dropped_timeline += 1
            continue

        item.source_page = matched_page
        page_text = source_map.get(matched_page, "")
        matched_line = _find_matching_line(item.evidence, page_text)
        item.activity = _repair_activity_from_table_row(item.activity, matched_line)
        if _is_non_activity_label(item.activity):
            dropped_timeline += 1
            continue

        activity_tokens = set(_meaningful_tokens(item.activity))
        evidence_tokens = set(_alnum_tokens(item.evidence)) | set(_alnum_tokens(page_text))
        if activity_tokens and (len(activity_tokens & evidence_tokens) / len(activity_tokens)) < 0.5:
            dropped_timeline += 1
            continue

        if _TENDER_NOISE_RE.search(f"{item.activity} {item.evidence}") and not _IMPL_ACTIVITY_RE.search(item.activity):
            filtered_tender_deadlines += 1
            continue
        if _PAYMENT_OR_SCORING_RE.search(f"{item.activity} {item.evidence}"):
            # Preserve rows that have a valid Month-N or Day-N deadline synthesised from a
            # deliverable-schedule table (they may carry a "Payment %" sibling column in evidence).
            has_valid_deadline = (
                _extract_month_number(item.deadline) is not None
                or _extract_day_number(item.deadline) is not None
            )
            if not has_valid_deadline:
                filtered_tender_deadlines += 1
                continue

        orig_dur_missing = item.duration == "Not specified"
        orig_dl_missing = item.deadline == "Not specified"

        # For items whose deadline is a synthesised "Month N" milestone, both the deadline
        # and the gap-derived duration are computed analytically — not literally present in the
        # evidence string — so skip evidence-grounding checks for these two fields.
        is_month_milestone = _extract_month_number(item.deadline) is not None

        for field in ("duration", "deadline"):
            value = getattr(item, field)
            if value == "Not specified":
                continue
            if is_month_milestone:
                continue  # synthesised values are inherently grounded
            if not _value_supported_in_evidence(
                value,
                item.evidence,
                page_text=page_text,
                require_duration_shape=(field == "duration"),
                require_deadline_shape=(field == "deadline"),
            ):
                setattr(item, field, "Not specified")
                reset_temporal_fields += 1

        _backfill_temporal_from_evidence(
            item,
            page_text,
            allow_duration_backfill=orig_dur_missing,
            allow_deadline_backfill=orig_dl_missing,
        )
        if (
            item.duration != "Not specified"
            and item.deadline != "Not specified"
            and normalize(item.deadline) == f"within {normalize(item.duration)}"
        ):
            item.deadline = "Not specified"
        verified_timeline.append(item)

    if any(
        item.duration != "Not specified" or item.deadline != "Not specified"
        for item in verified_timeline
    ):
        verified_timeline = [
            item
            for item in verified_timeline
            if item.duration != "Not specified" or item.deadline != "Not specified"
        ]

    report.implementation_timeline = verified_timeline
    report.conflicts.extend(_detect_timeline_conflicts(verified_timeline))

    if dropped_facts:
        report.validation_warnings.append(
            f"Removed {dropped_facts} extracted fact(s) lacking grounded source evidence."
        )
    if dropped_timeline:
        report.validation_warnings.append(
            f"Removed {dropped_timeline} timeline item(s) lacking grounded source evidence."
        )
    if reset_temporal_fields:
        report.validation_warnings.append(
            f"Reset {reset_temporal_fields} unsupported duration/deadline value(s) to 'Not specified'."
        )
    if filtered_tender_deadlines:
        report.validation_warnings.append(
            f"Filtered {filtered_tender_deadlines} tender/bid submission date(s) from implementation timeline."
        )

    return report


def deduplicate_report(
    report: ProjectReport,
    semantic_threshold: float | None = None,
) -> ProjectReport:
    """Remove exact and semantically redundant facts (within and across list sections) and duplicate timeline items."""
    threshold = (
        semantic_threshold
        if semantic_threshold is not None
        else CONFIG.semantic_dedup_threshold
    )
    cross_threshold = max(0.88, threshold)
    prior_list_texts: list[str] = []

    for section in _NARRATIVE_SECTIONS:
        items = getattr(report, section)
        if not items:
            continue

        # Pass 1: clean leading bullets, drop placeholders, and exact normalized dedup.
        exact_unique = {}
        for item in items:
            cleaned = _strip_bullet_prefix(item.content)
            if _is_placeholder_text(cleaned):
                continue
            item.content = cleaned
            key = normalize(cleaned)
            if key and key not in exact_unique:
                exact_unique[key] = item
        deduped = list(exact_unique.values())

        # Pass 2: within-section semantic deduplication preserving the first/richer statement.
        if len(deduped) > 1:
            texts = [item.content for item in deduped]
            sim_matrix, _ = compute_similarity_matrix(texts, texts)
            keep_indices: list[int] = []
            for idx in range(len(deduped)):
                if not any(sim_matrix[idx][kept] >= threshold for kept in keep_indices):
                    keep_indices.append(idx)
            deduped = [deduped[idx] for idx in keep_indices]

        # Pass 3: cross-section semantic dedup across bullet list sections.
        if section != "project_overview" and deduped:
            if prior_list_texts:
                cross_sim, _ = compute_similarity_matrix([item.content for item in deduped], prior_list_texts)
                deduped = [
                    item
                    for idx, item in enumerate(deduped)
                    if not any(score >= cross_threshold for score in cross_sim[idx])
                ]
            prior_list_texts.extend(item.content for item in deduped)

        setattr(report, section, deduped)

    unique_timeline: dict[tuple[str, str, str], object] = {}
    for item in report.implementation_timeline:
        key = (
            _strip_deliverable_prefix(item.activity),
            normalize(item.duration),
            normalize(item.deadline),
        )
        existing = unique_timeline.get(key)
        if existing is None or (
            not _extract_deliverable_code(existing.activity) and _extract_deliverable_code(item.activity)
        ):
            unique_timeline[key] = item
    report.implementation_timeline = list(unique_timeline.values())
    return report


def validate_consolidated_summaries(
    summaries: ConsolidatedSummaries | None,
    verified_report: ProjectReport,
) -> dict[str, str]:
    """Validate Pass 2 synthesized summaries against verified facts, blocking placeholders and cross-duplicates."""
    grounded_years: set[str] = set()
    for section in _NARRATIVE_SECTIONS:
        for fact in getattr(verified_report, section):
            grounded_years.update(_YEAR_RE.findall(fact.content))
            grounded_years.update(_YEAR_RE.findall(fact.evidence))

    def _safe_text(text: str) -> bool:
        years = set(_YEAR_RE.findall(text or ""))
        return years.issubset(grounded_years)

    result: dict[str, str] = {}
    if verified_report.project_overview:
        overview_text = _strip_bullet_prefix(summaries.project_overview) if summaries else ""
        if (
            overview_text
            and not _is_placeholder_text(overview_text)
            and _safe_text(overview_text)
        ):
            result["project_overview"] = overview_text
        else:
            fallback_ov = [
                _strip_bullet_prefix(f.content)
                for f in verified_report.project_overview
                if not _is_placeholder_text(f.content)
            ]
            if fallback_ov:
                result["project_overview"] = " ".join(fallback_ov[:3])

    seen_across_norm: set[str] = set()
    seen_across_texts: list[str] = []
    for field in (
        "scope_of_work",
        "project_objectives",
        "proposed_methodology",
        "additional_information",
    ):
        verified_items = getattr(verified_report, field)
        if not verified_items:
            continue

        raw_lines = list(getattr(summaries, field, [])) if summaries is not None else []
        seen_bullets: set[str] = set()
        bullets: list[str] = []

        def _accept_candidates(candidates: list[str]) -> None:
            clean_cands: list[str] = []
            local_seen: set[str] = set()
            for raw_line in candidates:
                line = _strip_bullet_prefix(raw_line)
                norm_line = normalize(line)
                if (
                    not line
                    or _is_placeholder_text(line)
                    or not _safe_text(line)
                    or norm_line in seen_bullets
                    or norm_line in seen_across_norm
                    or norm_line in local_seen
                ):
                    continue
                local_seen.add(norm_line)
                clean_cands.append(line)

            if not clean_cands:
                return

            sim_prior = (
                compute_similarity_matrix(clean_cands, seen_across_texts)[0]
                if seen_across_texts
                else None
            )
            for idx, line in enumerate(clean_cands):
                if sim_prior is not None and any(score >= 0.88 for score in sim_prior[idx]):
                    continue
                norm_line = normalize(line)
                if norm_line in seen_bullets:
                    continue
                seen_bullets.add(norm_line)
                bullets.append(line)
                if len(bullets) >= 8:
                    break

        _accept_candidates(raw_lines)
        if not bullets:
            _accept_candidates([fact.content for fact in verified_items])

        if bullets:
            seen_across_norm.update(seen_bullets)
            seen_across_texts.extend(bullets)
            result[field] = "\n".join(bullets)

    return result

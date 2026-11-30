"""Formatted Microsoft Word (.docx) report generator complying with assessment specifications."""

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

from src.schemas import ProjectReport


_FONT_NAME = "Calibri"
_DARK_TEXT = RGBColor(0x11, 0x18, 0x27)
_HEADER_BG_HEX = "1B365D"
_ALT_ROW_BG_HEX = "F4F7FA"
_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _style_run(
    run,
    size_pt: int,
    bold: bool = False,
    color: RGBColor = _DARK_TEXT,
) -> None:
    """Apply consistent font face, point size, weight, and color to a run."""
    run.font.name = _FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color


def _set_cell_shading(cell, fill_hex: str) -> None:
    """Apply solid background fill shading to a Word table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _add_section_heading(doc: Document, text: str) -> None:
    """Add a 14 pt bold section heading with explicit style and run formatting."""
    heading = doc.add_heading(level=1)
    heading.paragraph_format.space_before = Pt(12)
    heading.paragraph_format.space_after = Pt(4)
    run = heading.add_run(text)
    _style_run(run, size_pt=14, bold=True, color=_DARK_TEXT)


def _add_body_paragraph(doc: Document, text: str, bullet: bool = False) -> None:
    """Add an 11 pt body paragraph (optionally bulleted) with explicit run formatting."""
    style_name = "List Bullet" if bullet else "Normal"
    paragraph = doc.add_paragraph(style=style_name)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    _style_run(run, size_pt=11, bold=False, color=_DARK_TEXT)


_PLACEHOLDER_VALUES = {
    "",
    "not specified",
    "not specified.",
    "not specified in the document",
    "not specified in the document.",
    "none",
    "none specified",
    "n/a",
    "na",
    "not applicable",
    "not available",
    "not mentioned",
}


def _clean_narrative_line(text: str) -> str:
    """Strip redundant bullet prefixes and filter placeholder strings."""
    cleaned = (text or "").strip().lstrip("-*•").strip()
    if cleaned.casefold() in _PLACEHOLDER_VALUES:
        return ""
    return cleaned


def _render_narrative_section(doc: Document, report: ProjectReport, title: str, field: str) -> None:
    """Render a narrative section using consolidated summaries when available or verified facts."""
    _add_section_heading(doc, title)

    summary_text = report.section_summaries.get(field, "").strip()
    if summary_text:
        lines = [c for line in summary_text.splitlines() if (c := _clean_narrative_line(line))]
        if not lines:
            _add_body_paragraph(doc, "Not specified in the document.")
            return
        use_bullets = field != "project_overview" and len(lines) > 1
        for line in lines:
            _add_body_paragraph(doc, line, bullet=use_bullets)
        return

    facts = getattr(report, field)
    clean_facts = [c for fact in facts if (c := _clean_narrative_line(fact.content))]
    if not clean_facts:
        _add_body_paragraph(doc, "Not specified in the document.")
        return

    use_bullets = field != "project_overview" and len(clean_facts) > 1
    for content in clean_facts:
        _add_body_paragraph(doc, content, bullet=use_bullets)


def _set_row_cant_split(row) -> None:
    """Prevent a table row from splitting across page breaks."""
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row) -> None:
    """Mark row 0 as a repeating header row across page breaks."""
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def _resolve_image_payload(entry) -> tuple[BytesIO, str]:
    """Normalize an artifact object or (bytes/path, caption) pair into (BytesIO, caption)."""
    if hasattr(entry, "image_path"):
        data = Path(entry.image_path).read_bytes()
        caption = getattr(entry, "caption", "") or ""
        return BytesIO(data), caption
    if isinstance(entry, tuple) and len(entry) >= 2:
        src, caption = entry[0], str(entry[1] or "")
        if isinstance(src, (bytes, bytearray)):
            return BytesIO(src), caption
        if isinstance(src, BytesIO):
            src.seek(0)
            return BytesIO(src.read()), caption
        return BytesIO(Path(src).read_bytes()), caption
    if isinstance(entry, (str, Path)):
        return BytesIO(Path(entry).read_bytes()), ""
    raise ValueError(f"Unsupported timeline image entry: {type(entry).__name__}")


def _add_scaled_picture_run(run, img_bytes: BytesIO, max_width_in: float = 6.6, max_height_in: float = 7.4) -> None:
    """Embed a raster image preserving aspect ratio within page margin bounds."""
    img_bytes.seek(0)
    with Image.open(img_bytes) as pil_img:
        w_px, h_px = pil_img.size
    img_bytes.seek(0)
    if w_px <= 0 or h_px <= 0:
        run.add_picture(img_bytes, width=Inches(max_width_in))
        return
    projected_h = (h_px / w_px) * max_width_in
    if projected_h > max_height_in:
        run.add_picture(img_bytes, height=Inches(max_height_in))
    else:
        run.add_picture(img_bytes, width=Inches(max_width_in))


def _xml_paragraph_text(el) -> str:
    """Extract clean text from a Word <w:p> element without OxmlElement.itertext() duplication."""
    return "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).strip()


def insert_timeline_images_into_docx(
    docx_data: bytes | BytesIO | str | Path,
    images: Sequence,
    save_path: str | Path | None = None,
) -> BytesIO:
    """Insert generated timeline image(s) right before the Implementation Timeline table inside a .docx."""
    if isinstance(docx_data, (str, Path)):
        doc_path = Path(docx_data)
        doc = Document(str(doc_path))
        effective_save = Path(save_path) if save_path else doc_path
    elif isinstance(docx_data, (bytes, bytearray)):
        doc = Document(BytesIO(docx_data))
        effective_save = Path(save_path) if save_path else None
    else:
        docx_data.seek(0)
        doc = Document(docx_data)
        effective_save = Path(save_path) if save_path else None

    if not images:
        out = BytesIO()
        doc.save(out)
        out.seek(0)
        return out

    body = doc.element.body
    children = list(body.iterchildren())

    heading_el = None
    table_el = None
    for idx, el in enumerate(children):
        if el.tag.endswith("}p"):
            txt = _xml_paragraph_text(el).casefold()
            if txt == "implementation timeline":
                heading_el = el
                for nxt in children[idx + 1 :]:
                    if nxt.tag.endswith("}tbl"):
                        table_el = nxt
                        break
                    if nxt.tag.endswith("}p"):
                        # Stop searching if another Heading 1 appears first.
                        p_pr = nxt.find(qn("w:pPr"))
                        p_style = p_pr.find(qn("w:pStyle")) if p_pr is not None else None
                        if p_style is not None and "heading" in (p_style.get(qn("w:val"), "")).casefold():
                            break
                break

    if table_el is None and doc.tables:
        table_el = doc.tables[0]._tbl

    # Remove previously inserted timeline visuals strictly between heading_el and table_el.
    if heading_el is not None and table_el is not None:
        between = False
        for el in list(body.iterchildren()):
            if el is heading_el:
                between = True
                continue
            if el is table_el:
                break
            if between and el.tag.endswith("}p"):
                has_drawing = el.find(".//" + qn("w:drawing")) is not None
                txt = _xml_paragraph_text(el)
                if has_drawing or txt.casefold().startswith("figure "):
                    body.remove(el)

    created_elements = []
    for entry in images:
        img_stream, caption = _resolve_image_payload(entry)

        img_p = doc.add_paragraph()
        img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        img_p.paragraph_format.space_before = Pt(4)
        img_p.paragraph_format.space_after = Pt(2)
        img_p.paragraph_format.keep_with_next = bool(caption)
        pic_run = img_p.add_run()
        _add_scaled_picture_run(pic_run, img_stream)
        created_elements.append(img_p._p)

        if caption:
            cap_p = doc.add_paragraph()
            cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap_p.paragraph_format.space_before = Pt(0)
            cap_p.paragraph_format.space_after = Pt(8)
            cap_p.paragraph_format.keep_with_next = True
            cap_run = cap_p.add_run(caption)
            _style_run(cap_run, size_pt=11, bold=False, color=_DARK_TEXT)
            cap_run.italic = True
            created_elements.append(cap_p._p)

    # Move newly built image + caption paragraphs right before the timeline table.
    if table_el is not None:
        for el in created_elements:
            table_el.addprevious(el)

    output = BytesIO()
    doc.save(output)
    output.seek(0)
    if effective_save is not None:
        effective_save.parent.mkdir(parents=True, exist_ok=True)
        effective_save.write_bytes(output.getvalue())
        output.seek(0)
    return output


def generate_report(report: ProjectReport) -> BytesIO:
    """Generate a professionally formatted Word (.docx) report from a validated ProjectReport."""
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = _FONT_NAME
    normal.font.size = Pt(11)
    normal.font.color.rgb = _DARK_TEXT

    if "List Bullet" in doc.styles:
        bullet_style = doc.styles["List Bullet"]
        bullet_style.font.name = _FONT_NAME
        bullet_style.font.size = Pt(11)
        bullet_style.font.color.rgb = _DARK_TEXT

    heading_style = doc.styles["Heading 1"]
    heading_style.font.name = _FONT_NAME
    heading_style.font.size = Pt(14)
    heading_style.font.bold = True
    heading_style.font.color.rgb = _DARK_TEXT

    # Centered, 16 pt, bold Project Name.
    title_paragraph = doc.add_paragraph()
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_paragraph.paragraph_format.space_after = Pt(14)
    title_run = title_paragraph.add_run(report.project_name or "Not specified")
    _style_run(title_run, size_pt=16, bold=True, color=_DARK_TEXT)

    for title, field in (
        ("Project Overview", "project_overview"),
        ("Scope of Work", "scope_of_work"),
        ("Project Objectives", "project_objectives"),
        ("Proposed Methodology", "proposed_methodology"),
    ):
        _render_narrative_section(doc, report, title, field)

    # Implementation Timeline Table.
    _add_section_heading(doc, "Implementation Timeline")
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    col_widths = [Inches(0.6), Inches(3.2), Inches(1.3), Inches(1.7)]
    headers = ["S.No", "Activity", "Duration", "Deadline"]
    _set_row_header(table.rows[0])
    _set_row_cant_split(table.rows[0])
    for idx, label in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = col_widths[idx]
        _set_cell_shading(cell, _HEADER_BG_HEX)
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_before = Pt(3)
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(label)
        _style_run(run, size_pt=11, bold=True, color=_WHITE)

    timeline_rows = report.implementation_timeline
    if not timeline_rows:
        row = table.add_row()
        _set_row_cant_split(row)
        row_cells = row.cells
        values = ["1", "Not specified", "Not specified", "Not specified"]
        for idx, value in enumerate(values):
            row_cells[idx].width = col_widths[idx]
            paragraph = row_cells[idx].paragraphs[0]
            run = paragraph.add_run(value)
            _style_run(run, size_pt=11, bold=False, color=_DARK_TEXT)
    else:
        for row_num, item in enumerate(timeline_rows, start=1):
            row = table.add_row()
            _set_row_cant_split(row)
            row_cells = row.cells
            values = [str(row_num), item.activity, item.duration, item.deadline]
            for idx, value in enumerate(values):
                row_cells[idx].width = col_widths[idx]
                if row_num % 2 == 0:
                    _set_cell_shading(row_cells[idx], _ALT_ROW_BG_HEX)
                paragraph = row_cells[idx].paragraphs[0]
                paragraph.paragraph_format.space_before = Pt(2)
                paragraph.paragraph_format.space_after = Pt(2)
                run = paragraph.add_run(value)
                _style_run(run, size_pt=11, bold=False, color=_DARK_TEXT)

    _render_narrative_section(doc, report, "Additional Information", "additional_information")

    output = BytesIO()
    doc.save(output)
    output.seek(0)
    return output

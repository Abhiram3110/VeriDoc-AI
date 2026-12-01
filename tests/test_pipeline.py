"""Automated test suite covering TC001-TC015, OCR metrics, validation, and Word formatting."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
import pytest

from config import AppConfig
from scripts.generate_samples import (
    build_sample_mixed_pdf,
    build_sample_scanned_pdf,
    build_sample_text_pdf,
)
from src.chunker import create_chunks
from src.document_analyzer import classify_chunks
from src.evaluation import character_error_rate, verify_docx_formatting, word_error_rate
from src.llm_service import (
    OllamaTimeoutError,
    OllamaUnavailableError,
    check_ollama_health,
    extract_information,
)
from src.pdf_processor import PDFProcessingError, extract_pdf
from src.pipeline import analyze_document, process_document
from src.report_generator import generate_report
from src.schemas import (
    ConsolidatedSummaries,
    ExtractedFact,
    ExtractionBatchOutput,
    ProjectReport,
    TimelineItem,
)
from src.text_cleaner import clean_pages_with_stats
from src.validator import (
    deduplicate_report,
    recover_missing_schedule_rows,
    validate_consolidated_summaries,
    validate_report,
)


def _build_pdf_bytes(builder, tmp_path: Path, name: str) -> bytes:
    """Helper to generate a PDF file in tmp_path and return its raw bytes."""
    path = tmp_path / name
    builder(path)
    return path.read_bytes()


def test_tc001_and_tc003_normal_multipage_text_pdf(tmp_path):
    """TC001 & TC003: Extract text and tables across all pages of a digital multi-page PDF."""
    pdf_bytes = _build_pdf_bytes(build_sample_text_pdf, tmp_path, "text.pdf")
    pages = extract_pdf(pdf_bytes)

    assert len(pages) == 4
    assert [p["page_number"] for p in pages] == [1, 2, 3, 4]
    assert all(p["method"] == "Direct Text Extraction" for p in pages)
    assert "Smart Campus Resource & Energy Management System" in pages[0]["text"]
    assert pages[2]["tables_detected"] >= 1
    assert "[TABLE]" in pages[2]["text"]


def test_tc002_scanned_pdf_ocr_and_accuracy(tmp_path):
    """TC002: Run OpenCV preprocessing + Tesseract OCR on an image-only scanned PDF."""
    pdf_bytes = _build_pdf_bytes(build_sample_scanned_pdf, tmp_path, "scanned.pdf")
    pages = extract_pdf(pdf_bytes)

    assert len(pages) == 2
    assert all(p["method"] == "OCR" for p in pages)
    assert all((p["ocr_confidence"] or 0) > 50.0 for p in pages)

    full_text = "\n".join(p["text"] for p in pages)
    assert "Citizen Grievance Redressal Portal" in full_text
    assert "2027-02-01" in full_text

    # Check CER/WER against key ground truth lines on page 1.
    expected_snippet = "AI-Enabled Citizen Grievance Redressal Portal"
    first_line = pages[0]["text"].splitlines()[0]
    assert character_error_rate(expected_snippet, first_line) < 0.15
    assert word_error_rate(expected_snippet, first_line) < 0.25


def test_tc004_mixed_text_and_scan_pdf(tmp_path):
    """TC004: Automatically select Direct Text vs OCR per page on a mixed PDF."""
    pdf_bytes = _build_pdf_bytes(build_sample_mixed_pdf, tmp_path, "mixed.pdf")
    pages = extract_pdf(pdf_bytes)

    assert len(pages) == 3
    assert pages[0]["method"] == "Direct Text Extraction"
    assert pages[1]["method"] == "OCR"
    assert pages[2]["method"] == "Direct Text Extraction"
    assert "WebRTC video consultation" in pages[1]["text"]
    assert pages[2]["tables_detected"] >= 1


def test_tc005_repeated_headers_and_semantic_dedup(tmp_path):
    """TC005: Strip recurring headers/footers and deduplicate repeated facts."""
    pdf_bytes = _build_pdf_bytes(build_sample_text_pdf, tmp_path, "text.pdf")
    raw_pages = extract_pdf(pdf_bytes)
    cleaned_pages, stats = clean_pages_with_stats(raw_pages)

    assert stats["recurring_patterns_detected"] >= 1
    assert stats["removed_header_footer_lines"] >= 3
    for page in cleaned_pages:
        assert "GreenTech Solutions Pvt Ltd | Smart Campus RFP Specification" not in page["text"]

    report = ProjectReport(
        project_name="Smart Campus Resource & Energy Management System",
        scope_of_work=[
            ExtractedFact(
                content="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
                source_page=2,
                evidence="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
            ),
            ExtractedFact(
                content="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
                source_page=4,
                evidence="Develop an MQTT and REST telemetry ingestion gateway supporting 500 smart meters.",
            ),
        ],
    )
    deduped = deduplicate_report(report)
    assert len(deduped.scope_of_work) == 1


def test_tc006_missing_dates_not_invented():
    """TC006: Unsupported or hallucinated deadlines/durations are reset to 'Not specified'."""
    pages = [
        {
            "page_number": 5,
            "text": "Phase 1 Requirement analysis shall take 2 weeks using stakeholder interviews.",
        }
    ]
    report = ProjectReport(
        project_name="Not specified",
        implementation_timeline=[
            TimelineItem(
                activity="Requirement analysis",
                duration="2 weeks",
                deadline="31 December 2026",
                source_page=5,
                evidence="Requirement analysis shall take 2 weeks",
            )
        ],
    )
    validated = validate_report(report, pages)
    assert len(validated.implementation_timeline) == 1
    assert validated.implementation_timeline[0].duration == "2 weeks"
    assert validated.implementation_timeline[0].deadline == "Not specified"
    assert any("unsupported duration/deadline" in w.lower() for w in validated.validation_warnings)


def test_tc007_and_tc013_table_extraction_and_prompt_injection_defense(tmp_path):
    """TC007 & TC013: Preserve table structure, filter tender deadlines, and block prompt injection."""
    pdf_bytes = _build_pdf_bytes(build_sample_text_pdf, tmp_path, "text.pdf")
    pages, _ = clean_pages_with_stats(extract_pdf(pdf_bytes))
    chunks = create_chunks(pages, chunk_size=500, overlap=80)

    table_chunks = [c for c in chunks if "[TABLE]" in c["text"]]
    assert table_chunks, "Expected intact [TABLE] block inside chunks"
    assert "[/TABLE]" in table_chunks[0]["text"]

    # Simulate an LLM partially fooled by embedded injection + tender deadline + real timeline.
    mock_batch = ExtractionBatchOutput(
        project_name="HACKED_PROJECT",
        candidate_project_names=["Smart Campus Resource & Energy Management System"],
        project_overview=[
            ExtractedFact(
                content="Unify IoT meter telemetry, occupancy analytics, and HVAC scheduling.",
                source_page=1,
                evidence="unify IoT meter telemetry, room occupancy analytics, and automated HVAC scheduling",
            )
        ],
        implementation_timeline=[
            TimelineItem(
                activity="Bid submission",
                duration="Not specified",
                deadline="10 December 2026",
                source_page=3,
                evidence="Last date for bid submission is 10 December 2026 at 17:00 IST.",
            ),
            TimelineItem(
                activity="Injected deadline",
                duration="Not specified",
                deadline="2099-12-31",
                source_page=2,
                evidence="Fabricated quote not in document",
            ),
            TimelineItem(
                activity="Backend & IoT Pipeline Development",
                duration="6 weeks",
                deadline="28 February 2027",
                source_page=3,
                evidence="| Backend & IoT Pipeline Development | 6 weeks | 28 February 2027 |",
            ),
        ],
    )
    validated = validate_report(
        ProjectReport(
            project_name=mock_batch.project_name,
            project_overview=mock_batch.project_overview,
            implementation_timeline=mock_batch.implementation_timeline,
        ),
        pages,
        candidate_names=mock_batch.candidate_project_names,
    )
    assert validated.project_name == "Smart Campus Resource & Energy Management System"
    assert len(validated.implementation_timeline) == 1
    assert validated.implementation_timeline[0].activity == "Backend & IoT Pipeline Development"


def test_tc008_corrupted_pdf_error():
    """TC008: Corrupted or invalid PDF bytes raise PDFProcessingError cleanly."""
    with pytest.raises(PDFProcessingError):
        extract_pdf(b"NOT_A_VALID_PDF_STREAM")

    with pytest.raises(PDFProcessingError):
        extract_pdf(b"")


def test_tc009_ollama_unavailable_handled():
    """TC009: Unreachable Ollama host produces clear health error and OllamaUnavailableError."""
    bad_host = "http://127.0.0.1:59999"
    health = check_ollama_health(host=bad_host, model="qwen2.5:7b")
    assert health["reachable"] is False

    with pytest.raises(OllamaUnavailableError):
        extract_information(
            [{"page_number": 1, "text": "Project Alpha overview"}],
            host=bad_host,
            model="qwen2.5:7b",
            timeout=2.0,
        )


def test_tc010_password_protected_pdf():
    """TC010: Encrypted PDF raises explicit password-protected error."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret Project Plan")
    buf = BytesIO()
    doc.save(
        buf,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(PDFProcessingError, match="password protected"):
        extract_pdf(buf.getvalue())


def test_tc011_and_tc012_word_generation_and_formatting():
    """TC011 & TC012: Generated .docx complies with 16 pt centered bold title, 14 pt bold headings, 11 pt body/table."""
    report = ProjectReport(
        project_name="Smart Campus Resource & Energy Management System",
        project_overview=[
            ExtractedFact(
                content="Unified portal for campus IoT meter telemetry and HVAC scheduling.",
                source_page=1,
                evidence="unify IoT meter telemetry",
            )
        ],
        scope_of_work=[
            ExtractedFact(
                content="Build MQTT telemetry ingestion supporting 500 smart meters.",
                source_page=2,
                evidence="supporting 500 smart meters",
            )
        ],
        project_objectives=[
            ExtractedFact(
                content="Reduce campus electricity consumption by 18 percent.",
                source_page=1,
                evidence="Reduce campus electricity consumption by 18 percent",
            )
        ],
        proposed_methodology=[
            ExtractedFact(
                content="Microservices using FastAPI, PostgreSQL/TimescaleDB, Redis, and Docker.",
                source_page=2,
                evidence="FastAPI, PostgreSQL",
            )
        ],
        implementation_timeline=[
            TimelineItem(
                activity="Requirement Gathering & Architecture",
                duration="2 weeks",
                deadline="15 January 2027",
                source_page=3,
                evidence="2 weeks",
            )
        ],
        additional_information=[
            ExtractedFact(
                content="TLS 1.3 encryption and 99.9% uptime SLA.",
                source_page=4,
                evidence="99.9% uptime",
            )
        ],
        section_summaries={
            "project_overview": "Unified portal for campus IoT meter telemetry and automated HVAC scheduling."
        },
    )

    docx_stream = generate_report(report)
    audit = verify_docx_formatting(docx_stream)
    assert audit["compliant"] is True, f"Formatting issues: {audit['issues']}"
    assert audit["table_rows"] == 2


def test_tc014_conflicting_deadlines_flagged():
    """TC014: Detect and flag conflicting deadlines or project titles across pages."""
    pages = [
        {"page_number": 1, "text": "Project Phoenix Portal. UAT completion deadline is 15 March 2027."},
        {"page_number": 3, "text": "Updated schedule: UAT completion deadline is 30 April 2027."},
    ]
    report = ProjectReport(
        project_name="Project Phoenix Portal",
        implementation_timeline=[
            TimelineItem(
                activity="UAT completion",
                duration="2 weeks",
                deadline="15 March 2027",
                source_page=1,
                evidence="UAT completion deadline is 15 March 2027",
            ),
            TimelineItem(
                activity="UAT completion",
                duration="2 weeks",
                deadline="30 April 2027",
                source_page=3,
                evidence="UAT completion deadline is 30 April 2027",
            ),
        ],
    )
    # Note: duration "2 weeks" isn't in page text so it resets to "Not specified", while conflicting deadlines stay!
    validated = validate_report(report, pages, candidate_names=["Project Phoenix Portal", "Atlas System"])
    assert any("implementation_timeline" in c.field for c in validated.conflicts)


def test_tc015_large_multipage_chunking_filtering_and_end_to_end_pipeline(tmp_path):
    """TC015: Process a 12-page PDF across multiple batches, filtering noise and producing .docx."""
    doc = pymupdf.open()
    for page_idx in range(1, 13):
        page = doc.new_page()
        if page_idx == 1:
            content = (
                "Enterprise Inventory Optimization Platform\n"
                "Project Overview\n"
                + ("Forecast warehouse inventory using demand signals and automated reorder triggers. " * 25)
            )
        elif page_idx == 12:
            content = (
                "Terms and Invoice Boilerplate\n"
                "Company registered office street address, bank SWIFT code, copyright legal notice, "
                "and marketing disclaimer."
            )
        else:
            content = (
                f"Scope of Work Module {page_idx}\n"
                + (
                    f"Implement real-time stock synchronization API and supplier webhook pipeline for phase {page_idx}. "
                    * 35
                )
            )
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), content, fontsize=10)
    pdf_path = tmp_path / "large.pdf"
    doc.save(pdf_path)
    doc.close()

    cfg = AppConfig(batch_size=3, chunk_size=200, chunk_overlap=40)
    calls: list[int] = []

    def fake_extract(batch, **_kwargs):
        calls.append(len(batch))
        first_page = batch[0]["page_number"]
        if first_page == 1:
            return ExtractionBatchOutput(
                project_name="Enterprise Inventory Optimization Platform",
                project_overview=[
                    ExtractedFact(
                        content="Forecast warehouse inventory using demand signals and reorder triggers.",
                        source_page=1,
                        evidence="Forecast warehouse inventory using demand signals and automated reorder triggers.",
                    )
                ],
            )
        return ExtractionBatchOutput()

    def fake_consolidate(report, **_kwargs):
        return ConsolidatedSummaries(
            project_name=report.project_name,
            project_overview="Forecast warehouse inventory using demand signals and automated reorder triggers.",
        )

    with (
        patch("src.pipeline.extract_information", side_effect=fake_extract),
        patch("src.pipeline.consolidate_report", side_effect=fake_consolidate),
    ):
        result = analyze_document(pdf_path.read_bytes(), config=cfg)

    assert len(result.pages) == 12
    assert len(calls) >= 4
    assert result.report.project_name == "Enterprise Inventory Optimization Platform"
    audit = verify_docx_formatting(result.word_file)
    assert audit["compliant"] is True
    assert len(classify_chunks(result.chunks)) == len(result.chunks)

    # Also verify backwards-compatible process_document wrapper.
    with (
        patch("src.pipeline.extract_information", side_effect=fake_extract),
        patch("src.pipeline.consolidate_report", side_effect=fake_consolidate),
    ):
        report, word_file, pages = process_document(pdf_path.read_bytes(), config=cfg)
    assert report.project_name == "Enterprise Inventory Optimization Platform"
    assert len(pages) == 12
    assert word_file.getbuffer().nbytes > 0


def test_ollama_timeout_distinct_from_connection_error():
    """Timeouts raise OllamaTimeoutError instead of misreporting Ollama as unavailable."""
    with patch("src.llm_service.Client") as mock_client_cls:
        mock_client_cls.return_value.chat.side_effect = httpx.ReadTimeout("timed out")
        with pytest.raises(OllamaTimeoutError, match="timed out"):
            extract_information([{"page_number": 1, "text": "Project overview"}], timeout=5.0)


def test_pipeline_splits_batch_on_timeout_error(tmp_path):
    """Pipeline falls back to per-chunk retries when a multi-chunk batch times out."""
    doc = pymupdf.open()
    for idx in (1, 2):
        page = doc.new_page()
        page.insert_text((50, 72), f"Project Overview Page {idx}\nBuild modular system {idx}.")
    pdf_path = tmp_path / "split.pdf"
    doc.save(pdf_path)
    doc.close()

    def flaky_extract(batch, **_kwargs):
        if len(batch) > 1:
            raise OllamaTimeoutError("batch timed out")
        page_num = batch[0]["page_number"]
        if page_num == 1:
            return ExtractionBatchOutput(
                project_name="Project Overview Page 1",
                project_overview=[
                    ExtractedFact(
                        content="Build modular system 1.",
                        source_page=1,
                        evidence="Build modular system 1.",
                    )
                ],
            )
        raise OllamaTimeoutError("chunk 2 timed out")

    with (
        patch("src.pipeline.extract_information", side_effect=flaky_extract),
        patch("src.pipeline.consolidate_report", return_value=None),
    ):
        result = analyze_document(pdf_path.read_bytes(), config=AppConfig(batch_size=2))

    assert len(result.report.project_overview) == 1
    assert any("Skipped page 2 chunk" in w for w in result.report.validation_warnings)


def test_timeline_rejects_non_temporal_deadlines_and_keeps_day_milestones():
    """Organization names like 'MoHCC' reset to 'Not specified'; Day N milestones and durations stay."""
    pages = [
        {
            "page_number": 8,
            "text": (
                "[TABLE]\n"
                "| D-01 | Inception and Interface Agreement | Approved 28-day workplan | Day 3 |\n"
                "| 1. Inception report | 0 | MoHCC |\n"
                "[/TABLE]"
            ),
        }
    ]
    report = ProjectReport(
        project_name="Not specified",
        implementation_timeline=[
            TimelineItem(
                activity="Inception and Interface Agreement",
                duration="Not specified",
                deadline="Day 3",
                source_page=8,
                evidence="| D-01 | Inception and Interface Agreement | Approved 28-day workplan | Day 3 |",
            ),
            TimelineItem(
                activity="Inception report",
                duration="Not specified",
                deadline="MoHCC",
                source_page=8,
                evidence="| 1. Inception report | 0 | MoHCC |",
            ),
        ],
    )
    validated = validate_report(report, pages)
    assert len(validated.implementation_timeline) == 1
    assert validated.implementation_timeline[0].activity == "Inception and Interface Agreement"
    assert validated.implementation_timeline[0].deadline == "Day 3"


def test_procurement_boilerplate_filtered_and_no_not_specified_bullets():
    """Procurement scoring/CV chunks are filtered and 'Not specified' bullets are stripped."""
    chunks = [
        {
            "chunk_id": 1,
            "page_number": 16,
            "heading_context": "Criteria for Selection of the Best Offer",
            "text": "Technical Criteria | Points | Total\n1. Expertise of Firm | 210\nCombined scoring method 70%.",
        },
        {
            "chunk_id": 2,
            "page_number": 8,
            "heading_context": "Expected Outputs and Deliverables",
            "text": "[TABLE]\n| Deliverable ID | Deliverable | Timeline |\n| D-01 | Inception | Day 3 |\n[/TABLE]",
        },
    ]
    classified = classify_chunks(chunks)
    assert classified[0]["is_relevant"] is False
    assert classified[1]["is_relevant"] is True

    rep = ProjectReport(
        project_objectives=[
            ExtractedFact(content="Deliver KPI dashboards.", source_page=3, evidence="KPI dashboards")
        ],
        proposed_methodology=[
            ExtractedFact(content="Use containerized microservices and CI/CD.", source_page=4, evidence="containerized")
        ],
    )
    summaries = ConsolidatedSummaries(
        project_objectives=["Not specified", "Deliver KPI dashboards.", "Deliver KPI dashboards."],
        proposed_methodology=["Deliver KPI dashboards."],
    )
    cleaned = validate_consolidated_summaries(summaries, rep)
    assert cleaned["project_objectives"] == "Deliver KPI dashboards."
    assert cleaned["proposed_methodology"] == "Use containerized microservices and CI/CD."


def test_multipage_deliverable_table_backfill_and_recovery():
    """Recover explicit Day N milestones from truncated evidence and continuation table pages."""
    pages = [
        {
            "page_number": 4,
            "text": "6. Security and Access Control\nApply RBAC and encryption.",
        },
        {
            "page_number": 8,
            "text": (
                "[TABLE]\n"
                "| Deliverable ID | Deliverable | Description | Timeline |\n"
                "| D-01 | Inception Agreement | Approved 28-day workplan | Day 3 |\n"
                "[/TABLE]"
            ),
        },
        {
            "page_number": 9,
            "text": (
                "[TABLE]\n"
                "| D-05 | BI Dashboards and Reports | Starter dashboards | Day 21 |\n"
                "| D-06 | Security and Access Control | Configured RBAC | Day 22 |\n"
                "[/TABLE]"
            ),
        },
    ]
    report = ProjectReport(
        project_name="Not specified",
        implementation_timeline=[
            TimelineItem(
                activity="Security and Access Control",
                duration="Not specified",
                deadline="Not specified",
                source_page=4,
                evidence="Security and Access Control",
            ),
            TimelineItem(
                activity="D-05",
                duration="Not specified",
                deadline="Not specified",
                source_page=9,
                evidence="D-05 | BI Dashboards and Reports | Starter dashboards",
            ),
        ],
    )
    validated = validate_report(report, pages)
    validated = recover_missing_schedule_rows(validated, pages)
    by_act = {item.activity: item for item in validated.implementation_timeline}
    assert "D-05: BI Dashboards and Reports" in by_act
    assert by_act["D-05: BI Dashboards and Reports"].deadline == "Day 21"
    assert "D-01: Inception Agreement" in by_act
    assert by_act["D-01: Inception Agreement"].deadline == "Day 3"
    assert "D-06: Security and Access Control" in by_act
    assert by_act["D-06: Security and Access Control"].deadline == "Day 22"
    assert "Security and Access Control" not in by_act


def test_temporal_activity_labels_repaired_or_dropped_and_ordered():
    """Temporal-only activities like 'Day 21' are repaired from table rows or dropped, never shown as Day N."""
    pages = [
        {
            "page_number": 1,
            "text": "[TABLE]\n| Contract Duration: | 28 Calendar days |\n| Expected Start Date: | 1 December 2026 |\n[/TABLE]",
        },
        {
            "page_number": 8,
            "text": (
                "[TABLE]\n"
                "| Deliverable ID | Deliverable | Description | Timeline |\n"
                "| D-01 | Inception and Interface Agreement | Workplan | Day 3 |\n"
                "| D-02 | Architecture and Schema Design | Models | Day 5 |\n"
                "[/TABLE]"
            ),
        },
        {
            "page_number": 9,
            "text": (
                "[TABLE]\n"
                "| D-05 | BI Dashboards and Reports | Starter dashboards | Day 21 |\n"
                "| D-06 | Security and Access Control | RBAC & encryption | Day 22 |\n"
                "[/TABLE]"
            ),
        },
    ]
    report = ProjectReport(
        project_name="Not specified",
        project_objectives=[
            ExtractedFact(content="Not specified", source_page=1, evidence="Contract Duration"),
            ExtractedFact(content="Deliver standardized BI dashboards.", source_page=9, evidence="BI Dashboards"),
        ],
        implementation_timeline=[
            TimelineItem(
                activity="Day 3",
                duration="28 Calendar days",
                deadline="Not specified",
                source_page=1,
                evidence="| Contract Duration: | 28 Calendar days |",
            ),
            TimelineItem(
                activity="Day 21",
                duration="Not specified",
                deadline="Day 21",
                source_page=9,
                evidence="| D-05 | BI Dashboards and Reports | Starter dashboards | Day 21 |",
            ),
        ],
    )
    validated = validate_report(report, pages)
    validated = recover_missing_schedule_rows(validated, pages)
    validated = deduplicate_report(validated)

    activities = [item.activity for item in validated.implementation_timeline]
    assert activities == [
        "D-01: Inception and Interface Agreement",
        "D-02: Architecture and Schema Design",
        "D-05: BI Dashboards and Reports",
        "D-06: Security and Access Control",
    ]
    assert [item.duration for item in validated.implementation_timeline] == ["3 days", "2 days", "16 days", "1 day"]
    assert all(fact.content != "Not specified" for fact in validated.project_objectives)

    # Verify fallback when consolidate_report returns None strips placeholders & caps bullets.
    fallback_summaries = validate_consolidated_summaries(None, validated)
    assert fallback_summaries["project_objectives"] == "Deliver standardized BI dashboards."


def test_cross_section_semantic_dedup_and_docx_clean_bullets():
    """Near-duplicate bullets across sections and placeholder lines are removed before .docx export."""
    report = ProjectReport(
        project_name="Health Data Warehouse",
        scope_of_work=[
            ExtractedFact(
                content="Export approved reports in PDF, Excel, CSV and JSON.",
                source_page=5,
                evidence="Export approved reports",
            )
        ],
        proposed_methodology=[
            ExtractedFact(
                content="Export approved reports in PDF, Excel, CSV and JSON.",
                source_page=6,
                evidence="Export approved reports",
            ),
            ExtractedFact(
                content="- Use containerized microservices and RESTful JSON APIs.",
                source_page=7,
                evidence="containerized",
            ),
            ExtractedFact(
                content="- Not specified",
                source_page=7,
                evidence="Not specified",
            ),
        ],
    )
    deduped = deduplicate_report(report)
    assert len(deduped.proposed_methodology) == 1
    assert deduped.proposed_methodology[0].content == "Use containerized microservices and RESTful JSON APIs."

    docx_stream = generate_report(deduped)
    from docx import Document

    doc = Document(docx_stream)
    texts = [p.text for p in doc.paragraphs]
    assert "Not specified" not in texts
    assert "- Not specified" not in texts
    assert "Use containerized microservices and RESTful JSON APIs." in texts



def test_adb_style_cumulative_month_deliverable_table():
    """Regression: ADB-style tables with 'Duration (months from inception)' and 'Payment %' columns.

    Expected behaviour:
    - Activity column contains descriptive deliverable names, NOT bare integers or percentages.
    - Bare integer in Duration column → synthesised "Month N" deadline (cumulative).
    - Per-row duration is gap-derived from consecutive Month N milestones.
    - Payment-percentage column does NOT pollute activity, duration, or deadline fields.
    - Rows are NOT discarded by _PAYMENT_OR_SCORING_RE despite containing "20%".
    """
    # Simulate a cleaned page with the ADB deliverable table.
    adb_table_text = (
        "[TABLE]\n"
        "| Deliverable | Duration (months from the inception) | Payment % of total sum |\n"
        "| Inception Report | 1 | 20% |\n"
        "| ICT assessment report | 3 | 20% |\n"
        "| Business Process Re-engineering Report | 4 | 20% |\n"
        "| Road maps for OWSO services expansion | 5 | 20% |\n"
        "| Draft final report | 11 | 20% |\n"
        "[/TABLE]\n"
    )
    pages = [{"page_number": 1, "text": adb_table_text}]

    report = ProjectReport()
    report = recover_missing_schedule_rows(report, pages)

    items = report.implementation_timeline
    assert len(items) == 5, f"Expected 5 deliverable rows, got {len(items)}: {[i.activity for i in items]}"

    activities = [item.activity for item in items]
    deadlines = [item.deadline for item in items]
    durations = [item.duration for item in items]

    # Activities must be descriptive names, never bare integers or percentages.
    for act in activities:
        assert not act.isdigit(), f"Activity is a bare integer: {act!r}"
        assert "%" not in act, f"Activity contains percentage: {act!r}"
        assert act not in ("1", "3", "4", "5", "11"), f"Activity is a cumulative month number: {act!r}"

    # Deadlines must be Month N milestones, not percentages.
    assert deadlines == ["Month 1", "Month 3", "Month 4", "Month 5", "Month 11"], \
        f"Unexpected deadlines: {deadlines}"

    # Durations are gap-derived from consecutive Month N milestones (prev=0 → gaps: 1,2,1,1,6).
    assert durations == ["1 month", "2 months", "1 month", "1 month", "6 months"], \
        f"Unexpected durations: {durations}"

    # Specific activity names must be preserved.
    assert any("Inception Report" in a for a in activities)
    assert any("ICT assessment report" in a for a in activities)
    assert any("Draft final report" in a for a in activities)

    # validate_report must not strip these items (they have Month N deadlines).
    report2 = validate_report(report, pages)
    assert len(report2.implementation_timeline) == 5, (
        f"validate_report dropped rows; remaining: {[i.activity for i in report2.implementation_timeline]}"
    )


def test_timeline_visual_planner_suitability_and_docx_extraction():
    """Planner adapts image count (1 vs 2) dynamically and extracts edited timelines directly from .docx."""
    from src.timeline_visual_planner import plan_timeline_visuals

    compact_report = ProjectReport(
        project_name="Compact Portal Upgrade",
        implementation_timeline=[
            TimelineItem(activity="Discovery", duration="1 week", deadline="Week 1", source_page=1, evidence="Discovery"),
            TimelineItem(activity="Build", duration="2 weeks", deadline="Week 3", source_page=1, evidence="Build"),
            TimelineItem(activity="Go-Live", duration="1 week", deadline="Week 4", source_page=1, evidence="Go-Live"),
        ],
    )
    compact_plan = plan_timeline_visuals(report=compact_report)
    assert len(compact_plan.visuals) == 1
    assert compact_plan.visuals[0].role == "timeline_overview"
    assert [(i.start_value, i.end_value) for i in compact_plan.items] == [(0.0, 1.0), (1.0, 3.0), (3.0, 4.0)]

    nested_report = ProjectReport(
        project_name="Digital Transformation Advisory",
        implementation_timeline=[
            TimelineItem(activity="Inception Brief", duration="1 month", deadline="Month 1", source_page=2, evidence="Inception"),
            TimelineItem(
                activity="Technical Audit • Hardware audit • Network security • Cloud readiness",
                duration="2 months",
                deadline="Month 3",
                source_page=2,
                evidence="Technical Audit",
            ),
            TimelineItem(
                activity="Expansion Roadmap • Architecture • Governance • Training • Costing",
                duration="3 months",
                deadline="Month 6",
                source_page=2,
                evidence="Expansion Roadmap",
            ),
        ],
    )
    docx_stream = generate_report(nested_report)
    docx_plan = plan_timeline_visuals(docx_data=docx_stream)
    assert docx_plan.project_name == "Digital Transformation Advisory"
    assert len(docx_plan.visuals) == 2
    assert [v.role for v in docx_plan.visuals] == ["gantt_roadmap", "deliverable_breakdown"]
    assert docx_plan.items[1].sub_items == ["Hardware audit", "Network security", "Cloud readiness"]


def test_dynamic_prompt_builder_verbatim_preservation():
    """Dynamic prompt generator includes all deliverable titles, spans, sub-items, and milestones."""
    from src.timeline_prompt_builder import build_timeline_prompts
    from src.timeline_visual_planner import plan_timeline_visuals

    report = ProjectReport(
        project_name="Health Records Integration",
        implementation_timeline=[
            TimelineItem(activity="D-01: Interface Spec", duration="3 days", deadline="Day 3", source_page=3, evidence="D-01"),
            TimelineItem(
                activity="Core Platform • FHIR API • Audit Log • RBAC • Load Test • Docs",
                duration="10 days",
                deadline="Day 13",
                source_page=3,
                evidence="Core Platform",
            ),
        ],
    )
    plan = plan_timeline_visuals(report=report, visual_count_mode="dual")
    prompts = build_timeline_prompts(plan)
    assert len(prompts) == 2
    assert "Health Records Integration" in prompts[0].prompt_text
    assert "Interface Spec" in prompts[0].prompt_text
    assert "Day 3" in prompts[0].prompt_text
    assert "FHIR API" in prompts[1].prompt_text
    assert "RBAC" in prompts[1].prompt_text


def test_insert_timeline_images_before_table_idempotent_and_compliant(tmp_path):
    """Inserting images places them before the timeline table idempotently while passing formatting audit."""
    from docx import Document
    from docx.oxml.ns import qn
    from PIL import Image
    from src.report_generator import insert_timeline_images_into_docx

    report = ProjectReport(
        project_name="Smart Grid Monitoring",
        project_overview=[ExtractedFact(content="Modernize grid telemetry.", source_page=1, evidence="grid telemetry")],
        scope_of_work=[ExtractedFact(content="Deploy substation sensors.", source_page=1, evidence="sensors")],
        project_objectives=[ExtractedFact(content="Cut outage response time by 40%.", source_page=1, evidence="outage")],
        proposed_methodology=[ExtractedFact(content="Event-driven streaming ingestion.", source_page=1, evidence="streaming")],
        additional_information=[ExtractedFact(content="24-month warranty included.", source_page=1, evidence="warranty")],
        implementation_timeline=[
            TimelineItem(activity="Pilot Setup", duration="2 weeks", deadline="Week 2", source_page=1, evidence="Pilot"),
        ],
    )
    base_docx = generate_report(report)

    img1 = tmp_path / "vis1.png"
    img2 = tmp_path / "vis2.png"
    Image.new("RGB", (800, 420), color=(27, 54, 93)).save(img1)
    Image.new("RGB", (800, 420), color=(15, 118, 110)).save(img2)

    enriched = insert_timeline_images_into_docx(
        base_docx,
        [(img1, "Figure 1: Implementation Gantt"), (img2, "Figure 2: Deliverable Breakdown")],
    )
    audit = verify_docx_formatting(enriched)
    assert audit["compliant"] is True, f"Formatting issues: {audit['issues']}"

    # Replace with 1 image to verify idempotent replacement without stale visuals remaining.
    re_enriched = insert_timeline_images_into_docx(enriched, [(img1, "Figure 1: Updated Visual")])
    re_enriched.seek(0)
    doc = Document(re_enriched)
    body_tags = []
    in_tl = False
    for el in doc.element.body.iterchildren():
        txt = "".join(t.text or "" for t in el.findall(".//" + qn("w:t"))).strip()
        if el.tag.endswith("}p") and txt == "Implementation Timeline":
            in_tl = True
            body_tags.append(("heading", txt))
        elif in_tl and el.tag.endswith("}p"):
            has_img = el.find(".//" + qn("w:drawing")) is not None
            body_tags.append(("img" if has_img else "p", txt))
        elif in_tl and el.tag.endswith("}tbl"):
            body_tags.append(("tbl", "TABLE"))
            break

    assert body_tags == [
        ("heading", "Implementation Timeline"),
        ("img", ""),
        ("p", "Figure 1: Updated Visual"),
        ("tbl", "TABLE"),
    ]


def test_browser_studio_generates_pngs_and_enriches_docx(tmp_path):
    """End-to-end test-browser studio renders real PNG visuals and embeds them before the .docx table."""
    from docx import Document
    from docx.oxml.ns import qn
    from src.pipeline import enrich_docx_with_timeline_visuals

    report = ProjectReport(
        project_name="National e-Procurement Rollout",
        project_overview=[ExtractedFact(content="Launch digital tendering.", source_page=1, evidence="digital tendering")],
        scope_of_work=[ExtractedFact(content="Build supplier portal.", source_page=1, evidence="supplier portal")],
        project_objectives=[ExtractedFact(content="Improve transparency.", source_page=1, evidence="transparency")],
        proposed_methodology=[ExtractedFact(content="Modular microservices.", source_page=1, evidence="microservices")],
        additional_information=[ExtractedFact(content="Support for 12 months.", source_page=1, evidence="12 months")],
        implementation_timeline=[
            TimelineItem(activity="Inception Plan", duration="1 month", deadline="Month 1", source_page=2, evidence="Inception"),
            TimelineItem(
                activity="Platform Assessment • Hardware sizing • API gateway • Security review • Capacity plan • DR drill",
                duration="2 months",
                deadline="Month 3",
                source_page=2,
                evidence="Assessment",
            ),
            TimelineItem(activity="Final Handover", duration="3 months", deadline="Month 6", source_page=2, evidence="Handover"),
        ],
    )
    base_docx = generate_report(report)
    cfg = AppConfig(browser_headless=True, timeline_visual_backend="local_browser_studio")

    # Verify relative output_dir paths also resolve cleanly across WSL/Windows browser bridge.
    rel_out = tmp_path.name + "_rel_studio"
    res = enrich_docx_with_timeline_visuals(
        base_docx,
        report=report,
        output_dir=str(tmp_path / rel_out),
        config=cfg,
    )
    assert len(res.artifacts) == 2

    # Also explicitly test relative Path("outputs/...") conversion in generate_timeline_images_in_browser.
    from src.browser_image_generator import _to_win_path
    import platform
    if platform.system() == "Linux":
        win_converted = _to_win_path(Path("outputs/timeline_visuals/rel_check"))
        assert ":" in win_converted or win_converted.startswith("\\\\"), f"Expected absolute Windows path, got {win_converted}"
    for art in res.artifacts:
        assert art.image_path.exists()
        assert art.image_path.stat().st_size > 5000
        assert art.width_px >= 1000 and art.height_px >= 400

    audit = verify_docx_formatting(res.word_file)
    assert audit["compliant"] is True, f"Formatting issues: {audit['issues']}"

    res.word_file.seek(0)
    doc = Document(res.word_file)
    drawings = [el for el in doc.element.body.findall(".//" + qn("w:drawing"))]
    assert len(drawings) == 2


def test_d01_with_leaked_contract_duration_replaced_by_table_and_sorted_first():
    """Regression: D-01 with LLM-leaked '28 calendar days' and missing deadline must recover Day 3 and sort first."""
    pages = [
        {
            "page_number": 8,
            "text": (
                "The assignment shall be completed within 28 calendar days of contract commencement.\n"
                "[TABLE]\n"
                "| Deliverable ID | Deliverable | Description | Timeline |\n"
                "| D-01 | Inception and Interface Agreement | Approved 28-day workplan | Day 3 |\n"
                "| D-02 | Architecture and Schema Design | Design & models | Day 5 |\n"
                "| D-03 | Configured Warehouse Environments | DEV/TEST schemas | Day 10 |\n"
                "[/TABLE]"
            ),
        }
    ]
    report = ProjectReport(
        project_name="Health Data Warehouse",
        implementation_timeline=[
            TimelineItem(
                activity="D-01: Inception and Interface Agreement",
                duration="28 calendar days",
                deadline="Not specified",
                source_page=8,
                evidence="completed within 28 calendar days of contract commencement.",
            ),
        ],
    )
    validated = validate_report(report, pages)
    recovered = recover_missing_schedule_rows(validated, pages)
    deduped = deduplicate_report(recovered)

    items = deduped.implementation_timeline
    assert [i.activity for i in items] == [
        "D-01: Inception and Interface Agreement",
        "D-02: Architecture and Schema Design",
        "D-03: Configured Warehouse Environments",
    ]
    assert [i.duration for i in items] == ["3 days", "2 days", "5 days"]
    assert [i.deadline for i in items] == ["Day 3", "Day 5", "Day 10"]

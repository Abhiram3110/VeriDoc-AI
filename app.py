"""Streamlit application for local OCR, semantic PDF analysis, human review, and Word report export."""

from pathlib import Path
import streamlit as st

from config import CONFIG, AppConfig
from src.llm_service import check_ollama_health
from src.pipeline import analyze_document, enrich_docx_with_timeline_visuals
from src.report_generator import generate_report, insert_timeline_images_into_docx
from src.schemas import ProjectReport, TimelineItem
from src.timeline_prompt_builder import build_timeline_prompts
from src.timeline_visual_planner import plan_timeline_visuals


st.set_page_config(
    page_title="AI PDF Analysis & Summarization Agent",
    page_icon="📄",
    layout="wide",
)

st.title("AI-Powered PDF Analysis & Summarization Agent")
st.caption("100% local processing via PyMuPDF, OpenCV, Tesseract OCR, Sentence Transformers, and Ollama")

_SAMPLES_DIR = Path(__file__).parent / "samples"
_NARRATIVE_LABELS = [
    ("Project Overview", "project_overview"),
    ("Scope of Work", "scope_of_work"),
    ("Project Objectives", "project_objectives"),
    ("Proposed Methodology", "proposed_methodology"),
    ("Additional Information", "additional_information"),
]


def _default_section_text(report: ProjectReport, field: str) -> str:
    """Resolve initial editable text for a report section."""
    placeholders = {"", "not specified", "not specified.", "none", "n/a", "not applicable", "not specified in the document."}
    summary = report.section_summaries.get(field, "").strip()
    if summary:
        lines = [
            line.strip().lstrip("-*•").strip()
            for line in summary.splitlines()
            if line.strip().lstrip("-*•").strip().casefold() not in placeholders
        ]
        if lines:
            return "\n".join(lines)
    facts = [
        fact.content.strip().lstrip("-*•").strip()
        for fact in getattr(report, field)
        if fact.content.strip().lstrip("-*•").strip().casefold() not in placeholders
    ]
    if not facts:
        return "Not specified in the document."
    return "\n".join(facts)


def _render_sidebar() -> AppConfig:
    """Render Ollama diagnostics, model selection, and pipeline configuration controls."""
    with st.sidebar:
        st.header("Local AI & OCR Settings")
        ollama_host = st.text_input("Ollama Host", value=CONFIG.ollama_host)
        default_model = st.text_input("Preferred Ollama Model", value=CONFIG.ollama_model)

        health = check_ollama_health(host=ollama_host, model=default_model)
        if health["reachable"]:
            pulled_models = health["models"]
            if health["model_available"]:
                options = [default_model] + [m for m in pulled_models if m != default_model]
                selected = st.selectbox("Active Local Model", options=options)
                st.success(f"Ollama online • `{selected}` ready")
                default_model = selected
            elif pulled_models:
                selected = st.selectbox("Active Local Model", options=pulled_models)
                st.success(f"Ollama online • Using `{selected}`")
                st.caption(f"Preferred model `{default_model}` is not pulled locally.")
                default_model = selected
            else:
                st.warning(
                    f"Ollama is online, but no models are pulled yet. "
                    f"Run `ollama pull qwen2.5:3b` (or `ollama pull {default_model}`)."
                )
        else:
            st.error("Ollama unavailable. Start `ollama serve` before running analysis.")

        st.divider()
        ocr_dpi = st.slider("OCR Render DPI", min_value=150, max_value=400, value=CONFIG.ocr_dpi, step=50)
        min_ocr_conf = st.slider(
            "OCR Adaptive Retry Threshold (%)",
            min_value=30.0,
            max_value=85.0,
            value=CONFIG.min_ocr_confidence,
            step=5.0,
        )
        relevance_threshold = st.slider(
            "Semantic Relevance Threshold",
            min_value=0.05,
            max_value=0.50,
            value=CONFIG.relevance_threshold,
            step=0.02,
        )

        st.divider()
        st.subheader("Timeline Visual Generator")
        backend_choice = st.selectbox(
            "Test Browser Backend",
            options=["local_browser_studio", "external_browser"],
            format_func=lambda v: (
                "Local Browser Visual Studio (Recommended)"
                if v == "local_browser_studio"
                else "External AI Generator Website"
            ),
            index=0 if CONFIG.timeline_visual_backend == "local_browser_studio" else 1,
        )
        external_url = CONFIG.external_image_gen_url
        if backend_choice == "external_browser":
            external_url = st.text_input(
                "External Image Generator URL",
                value=CONFIG.external_image_gen_url,
            )
        st.session_state["auto_embed_visuals"] = st.checkbox(
            "Auto-open test browser & paste visual(s) after analysis",
            value=True,
        )

    return AppConfig(
        ollama_host=ollama_host,
        ollama_model=default_model,
        ollama_num_ctx=CONFIG.ollama_num_ctx,
        ollama_timeout=CONFIG.ollama_timeout,
        embedding_model=CONFIG.embedding_model,
        ocr_dpi=ocr_dpi,
        ocr_lang=CONFIG.ocr_lang,
        min_direct_text_chars=CONFIG.min_direct_text_chars,
        min_ocr_confidence=min_ocr_conf,
        chunk_size=CONFIG.chunk_size,
        chunk_overlap=CONFIG.chunk_overlap,
        relevance_threshold=relevance_threshold,
        batch_size=CONFIG.batch_size,
        semantic_dedup_threshold=CONFIG.semantic_dedup_threshold,
        tesseract_cmd=CONFIG.tesseract_cmd,
        timeline_visual_backend=backend_choice,
        external_image_gen_url=external_url,
        browser_profile_dir=CONFIG.browser_profile_dir,
        browser_headless=CONFIG.browser_headless,
    )


runtime_config = _render_sidebar()

sample_files = sorted(_SAMPLES_DIR.glob("*.pdf")) if _SAMPLES_DIR.exists() else []
input_col, sample_col = st.columns([2, 1])

with input_col:
    uploaded_file = st.file_uploader("Upload Project PDF Document", type=["pdf"])

with sample_col:
    sample_names = ["(None)"] + [path.name for path in sample_files]
    selected_sample = st.selectbox("Or load a bundled sample PDF", options=sample_names)

active_name: str | None = None
active_bytes: bytes | None = None
if uploaded_file is not None:
    active_name = uploaded_file.name
    active_bytes = uploaded_file.getvalue()
elif selected_sample != "(None)":
    sample_path = _SAMPLES_DIR / selected_sample
    if sample_path.exists():
        active_name = sample_path.name
        active_bytes = sample_path.read_bytes()

def _run_timeline_visual_enrichment(
    state_dict: dict,
    report: ProjectReport,
    config: AppConfig,
    visual_count_mode: str = "auto",
    use_ollama_polish: bool = False,
    custom_prompts: dict[str, str] | None = None,
    progress_cb=None,
) -> None:
    """Plan, open test browser to render visual(s), and paste them into state word_bytes."""
    stem = Path(state_dict["filename"]).stem.replace(" ", "_")
    out_dir = Path(__file__).resolve().parent / "outputs" / "timeline_visuals" / stem
    try:
        vis_result = enrich_docx_with_timeline_visuals(
            state_dict["word_bytes"],
            report=report,
            visual_count_mode=visual_count_mode,
            use_ollama_polish=use_ollama_polish,
            custom_prompts=custom_prompts,
            output_dir=str(out_dir),
            config=config,
            progress=progress_cb,
        )
        state_dict["word_bytes"] = vis_result.word_file.getvalue()
        state_dict["visual_prompts"] = {
            spec.visual_id: spec.prompt_text for spec in vis_result.prompts
        }
        state_dict["visual_images"] = [
            {
                "visual_id": art.visual_id,
                "title": art.title,
                "caption": art.caption,
                "path": str(art.image_path),
                "prompt_text": art.prompt_text,
                "backend_used": art.backend_used,
            }
            for art in vis_result.artifacts
        ]
        state_dict["visual_error"] = None
    except Exception as exc:
        state_dict["visual_error"] = str(exc)


if active_bytes is not None and active_name is not None:
    st.info(f"Selected PDF: **{active_name}** ({len(active_bytes) / 1024:.1f} KB)")
    if st.button("Analyze Document", type="primary"):
        st.session_state.pop("analysis", None)
        progress_box = st.empty()
        try:
            result = analyze_document(
                active_bytes,
                progress=progress_box.info,
                config=runtime_config,
            )
            analysis_state = {
                "filename": active_name,
                "report_dict": result.report.model_dump(),
                "word_bytes": result.word_file.getvalue(),
                "pages": result.pages,
                "chunks": result.chunks,
                "filtered_chunks": result.filtered_chunks,
                "cleaning_stats": result.cleaning_stats,
                "timings": result.timings,
                "visual_images": [],
                "visual_prompts": {},
                "visual_error": None,
            }
            if st.session_state.get("auto_embed_visuals", True) and result.report.implementation_timeline:
                _run_timeline_visual_enrichment(
                    analysis_state,
                    report=result.report,
                    config=runtime_config,
                    progress_cb=progress_box.info,
                )
            st.session_state["analysis"] = analysis_state
            img_count = len(analysis_state.get("visual_images", []))
            visual_note = f" Embedded {img_count} timeline visual(s) before the timeline table." if img_count else ""
            progress_box.success(
                f"Analysis complete in {result.timings.get('total', 0):.2f}s.{visual_note} "
                "Review the summary below or download the Word report."
            )
        except Exception as exc:
            progress_box.error(f"Processing failed: {exc}")

if "analysis" in st.session_state:
    state = st.session_state["analysis"]
    report = ProjectReport.model_validate(state["report_dict"])
    pages = state["pages"]

    ocr_pages = sum(1 for p in pages if p["method"] == "OCR")
    hybrid_pages = sum(1 for p in pages if p["method"] == "Hybrid (Text + OCR)")
    text_pages = len(pages) - ocr_pages - hybrid_pages
    ocr_confs = [p["ocr_confidence"] for p in pages if p.get("ocr_confidence") is not None]
    avg_conf = f"{sum(ocr_confs) / len(ocr_confs):.1f}%" if ocr_confs else "N/A"

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Pages", len(pages))
    m2.metric("Direct Text Pages", text_pages)
    m3.metric("OCR / Hybrid Pages", f"{ocr_pages} / {hybrid_pages}")
    m4.metric("Avg OCR Confidence", avg_conf)
    m5.metric("Noise Chunks Filtered", len(state["filtered_chunks"]))

    for conflict in report.conflicts:
        st.warning(
            f"**Conflict detected in `{conflict.field}`** (Pages {conflict.source_pages}): "
            f"{', '.join(conflict.values)} — {conflict.note}"
        )
    for warning in report.validation_warnings:
        st.info(f"Validation check: {warning}")

    if state.get("visual_error"):
        st.warning(f"Timeline visual browser notice: {state['visual_error']}")

    tab_preview, tab_visuals, tab_json, tab_pages, tab_download = st.tabs(
        [
            "Report Preview & Review",
            "Timeline Visuals (.docx Embedder)",
            "Structured JSON & Evidence",
            "Extraction & Semantic Filtering",
            "Download Word (.docx)",
        ]
    )

    with tab_preview:
        st.subheader("Human Verification & Summary Review")
        st.caption(
            "Verify or refine extracted content before downloading. "
            "Export formatting enforces centered 16 pt bold title, 14 pt bold headings, and 11 pt body text."
        )
        edited_name = st.text_input("Project Name", value=report.project_name)
        edited_sections: dict[str, str] = {}
        for label, field in _NARRATIVE_LABELS:
            edited_sections[field] = st.text_area(
                label,
                value=_default_section_text(report, field),
                height=110,
            )

        st.markdown("#### Implementation Timeline")
        timeline_rows = [
            {
                "Activity": item.activity,
                "Duration": item.duration,
                "Deadline": item.deadline,
                "Source Page": item.source_page,
            }
            for item in report.implementation_timeline
        ]
        edited_timeline = st.data_editor(
            timeline_rows or [{"Activity": "Not specified", "Duration": "Not specified", "Deadline": "Not specified", "Source Page": 1}],
            num_rows="dynamic",
            use_container_width=True,
        )

        if st.button("Apply Edits & Regenerate Word Report"):
            updated_report = report.model_copy(deep=True)
            updated_report.project_name = edited_name.strip() or "Not specified"
            updated_report.section_summaries = {
                field: text.strip()
                for field, text in edited_sections.items()
                if text.strip() and text.strip() != "Not specified in the document."
            }
            new_timeline: list[TimelineItem] = []
            for row in edited_timeline:
                act = str(row.get("Activity", "")).strip()
                if not act or act == "Not specified":
                    continue
                new_timeline.append(
                    TimelineItem(
                        activity=act,
                        duration=str(row.get("Duration", "Not specified")).strip() or "Not specified",
                        deadline=str(row.get("Deadline", "Not specified")).strip() or "Not specified",
                        source_page=int(row.get("Source Page", 1) or 1),
                        evidence="Reviewed in Streamlit UI",
                    )
                )
            updated_report.implementation_timeline = new_timeline
            regenerated = generate_report(updated_report)
            state["report_dict"] = updated_report.model_dump()
            state["word_bytes"] = regenerated.getvalue()
            state["visual_prompts"] = {}
            if new_timeline and (state.get("visual_images") or st.session_state.get("auto_embed_visuals", True)):
                _run_timeline_visual_enrichment(
                    state,
                    report=updated_report,
                    config=runtime_config,
                    visual_count_mode=st.session_state.get("visual_count_mode", "auto"),
                    use_ollama_polish=st.session_state.get("polish_prompt_ollama", False),
                )
            elif not new_timeline:
                state["visual_images"] = []
            report = updated_report
            st.success("Word document updated with your verified edits.")

    with tab_visuals:
        st.subheader("Dynamic Prompt, Test Browser Generation & .docx Embedding")
        st.caption(
            "Reads the generated Implementation Timeline table, decides whether 1 unified roadmap or "
            "2 split visuals (Gantt + Workstream Breakdown) is best, dynamically builds visual prompts, "
            "opens a test browser to generate PNG(s), and embeds them right before the table in the same .docx."
        )

        col_mode, col_polish = st.columns([1, 1])
        with col_mode:
            visual_mode = st.selectbox(
                "Visual Image Count Strategy",
                options=["auto", "single", "dual"],
                format_func=lambda m: {
                    "auto": "Auto-select (1 or 2 images based on table complexity)",
                    "single": "Force 1 Image (Unified Roadmap)",
                    "dual": "Force 2 Images (Gantt + Deliverable Breakdown)",
                }[m],
                key="visual_count_mode",
            )
        with col_polish:
            polish_with_llm = st.checkbox(
                "Refine prompt phrasing with local Ollama",
                value=False,
                key="polish_prompt_ollama",
            )

        current_plan = plan_timeline_visuals(
            report=report,
            docx_data=state["word_bytes"],
            visual_count_mode=visual_mode,
        )
        if not current_plan.visuals:
            st.info("No non-empty Implementation Timeline rows found to visualize.")
        else:
            st.info(
                f"Planned **{len(current_plan.visuals)}** visual(s) for **{len(current_plan.items)}** timeline rows: "
                + "; ".join(v.rationale for v in current_plan.visuals)
            )
            default_specs = build_timeline_prompts(
                current_plan,
                use_ollama_polish=False,
            )
            saved_overrides = state.get("visual_prompts") or {}
            prompt_inputs: dict[str, str] = {}
            for idx, spec in enumerate(default_specs, start=1):
                prompt_inputs[spec.visual_id] = st.text_area(
                    f"Dynamic Prompt {idx}: {spec.title}",
                    value=saved_overrides.get(spec.visual_id, spec.prompt_text),
                    height=180,
                    key=f"prompt_edit_{spec.visual_id}_{visual_mode}",
                )

            if st.button("Open Test Browser & Embed Timeline Visual(s)", type="primary"):
                vis_status = st.empty()
                _run_timeline_visual_enrichment(
                    state,
                    report=report,
                    config=runtime_config,
                    visual_count_mode=visual_mode,
                    use_ollama_polish=polish_with_llm,
                    custom_prompts=None if polish_with_llm else prompt_inputs,
                    progress_cb=vis_status.info,
                )
                if state.get("visual_error"):
                    vis_status.warning(state["visual_error"])
                else:
                    vis_status.success(
                        f"Generated {len(state.get('visual_images', []))} visual(s) via test browser "
                        "and embedded them right before the Implementation Timeline table."
                    )

            with st.expander("Or upload custom image(s) saved from browser and paste before table"):
                uploaded_imgs = st.file_uploader(
                    "Upload PNG/JPG timeline visuals",
                    type=["png", "jpg", "jpeg", "webp"],
                    accept_multiple_files=True,
                    key="custom_timeline_imgs",
                )
                if uploaded_imgs and st.button("Paste Uploaded Image(s) Right Before Table"):
                    stem = Path(state["filename"]).stem.replace(" ", "_")
                    upload_dir = Path(__file__).resolve().parent / "outputs" / "timeline_visuals" / stem
                    upload_dir.mkdir(parents=True, exist_ok=True)
                    custom_artifacts = []
                    for idx, uf in enumerate(uploaded_imgs, start=1):
                        dest = upload_dir / f"manual_{idx}_{uf.name}"
                        dest.write_bytes(uf.getvalue())
                        caption = (
                            default_specs[idx - 1].caption
                            if idx - 1 < len(default_specs)
                            else f"Figure {idx}: Implementation Timeline Visual"
                        )
                        custom_artifacts.append((dest, caption))
                    state["word_bytes"] = insert_timeline_images_into_docx(
                        state["word_bytes"],
                        custom_artifacts,
                    ).getvalue()
                    state["visual_images"] = [
                        {
                            "visual_id": f"manual_{idx}",
                            "title": cap,
                            "caption": cap,
                            "path": str(dest),
                            "prompt_text": "",
                            "backend_used": "manual_upload",
                        }
                        for idx, (dest, cap) in enumerate(custom_artifacts, start=1)
                    ]
                    state["visual_error"] = None
                    st.success("Uploaded image(s) embedded right before the Implementation Timeline table.")

        if state.get("visual_images"):
            st.markdown("#### Embedded Timeline Visuals (Placed Right Before Table)")
            for art in state["visual_images"]:
                img_path = Path(art["path"])
                if img_path.exists():
                    st.image(str(img_path), caption=f"{art['caption']} ({art['backend_used']})")

    with tab_json:
        st.subheader("Verified Extraction & Source Evidence")
        for label, field in _NARRATIVE_LABELS:
            facts = getattr(report, field)
            with st.expander(f"{label} ({len(facts)} verified facts)", expanded=bool(facts)):
                if not facts:
                    st.write("Not specified in the document.")
                for fact in facts:
                    st.markdown(f"- **{fact.content}** *(Page {fact.source_page})*")
                    st.caption(f"Evidence: \"{fact.evidence}\"")
        st.subheader("Raw JSON Payload")
        st.json(state["report_dict"])

    with tab_pages:
        st.subheader("Page-by-Page Extraction Telemetry")
        page_summary = [
            {
                "Page": p["page_number"],
                "Method": p["method"],
                "OCR Confidence (%)": p.get("ocr_confidence"),
                "Tables Detected": p.get("tables_detected", 0),
                "Warnings": "; ".join(p.get("warnings", [])) or "None",
            }
            for p in pages
        ]
        st.dataframe(page_summary, use_container_width=True)
        st.caption(
            f"Recurring header/footer patterns removed: "
            f"{state['cleaning_stats'].get('recurring_patterns_detected', 0)} "
            f"({state['cleaning_stats'].get('removed_header_footer_lines', 0)} lines)"
        )

        with st.expander("Semantic Chunk Classification & Filtered Noise"):
            for chunk in state["chunks"]:
                status_tag = "KEPT" if chunk.get("is_relevant", True) else "FILTERED"
                st.markdown(
                    f"**Chunk {chunk['chunk_id']} (Page {chunk['page_number']}) — {status_tag}** | "
                    f"Categories: `{', '.join(chunk.get('categories', []))}` | "
                    f"Relevance: `{chunk.get('relevance')}`"
                )
                if chunk.get("filter_reason"):
                    st.caption(f"Filter reason: {chunk['filter_reason']}")
                st.text(chunk["text"][:400] + ("..." if len(chunk["text"]) > 400 else ""))

        with st.expander("Cleaned Page Text"):
            for page in pages:
                st.markdown(f"**Page {page['page_number']}** ({page['method']})")
                st.text(page["text"])

    with tab_download:
        st.subheader("Download Professionally Formatted Word Report")
        st.markdown(
            "- **Project Name:** Centered, 16 pt, Bold (`Calibri`)\n"
            "- **Section Headings:** 14 pt, Bold (`Calibri`)\n"
            "- **Body Content & Timeline Table:** 11 pt (`Calibri`)\n"
        )
        base_stem = Path(state["filename"]).stem.replace(" ", "_")
        if state.get("visual_images"):
            st.success(
                f"{len(state['visual_images'])} timeline visual(s) are embedded inside "
                "`Implementation Timeline` right before the table."
            )
        st.download_button(
            label="Download Project_Summary.docx",
            data=state["word_bytes"],
            file_name=f"{base_stem}_Summary.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            type="primary",
        )

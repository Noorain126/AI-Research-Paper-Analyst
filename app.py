from concurrent.futures import ThreadPoolExecutor
import html
import json
import os
import tempfile
import time
import pandas as pd
import streamlit as st

# Person A's modules
from pdf_reader import pdf_to_text
from text_processor import clean_text, make_chunks
from llm_extractor import extract_methodology_and_datasets
from json_builder import build_final_json, validate_json

# Person B's modules
from prompts_b import extract_results_and_limitations, call_gemini
from comparer import (
    build_comparison_table,
    generate_comparison_summary,
    format_text_field,
)

st.set_page_config(
    page_title="AI Research Paper Analyst",
    page_icon="📑",
    layout="wide",
)

st.markdown(
    """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.hero-box {
    background: linear-gradient(135deg, #1E1B4B 0%, #312E81 50%, #0F766E 100%);
    padding: 2rem 2.2rem;
    border-radius: 18px;
    border: 1px solid rgba(165, 180, 252, 0.25);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    margin-bottom: 1.2rem;
}
.hero-title {
    font-size: 2.25rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    color: #CBD5E1;
    font-size: 1.02rem;
    margin: 0.5rem 0 1rem 0;
}
.pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #F8FAFC;
    padding: 0.28rem 0.78rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 0.45rem;
    margin-bottom: 0.3rem;
}
.step-row {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 1.2rem;
}
.step-chip {
    flex: 1;
    min-width: 150px;
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 12px;
    padding: 0.65rem 0.9rem;
    font-size: 0.86rem;
    color: #E2E8F0;
    text-align: center;
}
.step-chip b {
    color: #818CF8;
}
.kpi-card {
    background: linear-gradient(180deg, #161E31 0%, #111827 100%);
    border: 1px solid #263148;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.kpi-label {
    font-size: 0.8rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.2rem;
}
.matrix-wrap {
    overflow-x: auto;
    border-radius: 14px;
    border: 1px solid #263148;
    margin-top: 0.5rem;
}
.matrix-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.92rem;
    background: #0F172A;
}
.matrix-table th {
    background: linear-gradient(90deg, #312E81, #1E3A8A);
    color: #FFFFFF;
    text-align: left;
    padding: 0.85rem 1rem;
    font-weight: 700;
    border-bottom: 1px solid #334155;
}
.matrix-table td {
    padding: 0.85rem 1rem;
    border-bottom: 1px solid #1E293B;
    vertical-align: top;
    color: #E2E8F0;
    line-height: 1.5;
}
.matrix-table tr:nth-child(even) td {
    background: #111C33;
}
.field-cell {
    font-weight: 700;
    color: #A5B4FC !important;
    width: 150px;
}
.paper-box {
    background: #111827;
    border: 1px solid #263148;
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22);
}
.paper-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    border-bottom: 1px solid #1F2937;
    padding-bottom: 0.7rem;
    margin-bottom: 0.9rem;
}
.paper-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #F8FAFC;
}
.year-badge {
    background: rgba(99, 102, 241, 0.2);
    color: #A5B4FC;
    border: 1px solid rgba(129, 140, 248, 0.4);
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.tag-chip {
    display: inline-block;
    background: rgba(20, 184, 166, 0.16);
    color: #5EEAD4;
    border: 1px solid rgba(45, 212, 191, 0.35);
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    margin: 0.15rem 0.3rem 0.15rem 0;
}
.muted-pill {
    display: inline-block;
    background: rgba(245, 158, 11, 0.15);
    color: #FCD34D;
    border: 1px solid rgba(251, 191, 36, 0.35);
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
}
.section-label {
    font-size: 0.78rem;
    font-weight: 700;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-top: 0.65rem;
    margin-bottom: 0.25rem;
}
.summary-panel {
    background: linear-gradient(180deg, rgba(15, 118, 110, 0.14) 0%, rgba(17, 24, 39, 0.9) 100%);
    border: 1px solid rgba(45, 212, 191, 0.3);
    border-left: 4px solid #14B8A6;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# Hero Banner
st.markdown(
    """
<div class="hero-box">
    <div class="hero-title">📑 AI Research Paper Analyst</div>
    <div class="hero-sub">Compare Methodology, Datasets, Results, and Limitations across multiple research papers in seconds.</div>
    <span class="pill">⚡ Parallel AI Pipeline</span>
    <span class="pill">🛡️ Zero-Hallucination Guard</span>
    <span class="pill">📊 Visual Matrix &amp; Analytics</span>
    <span class="pill">💬 Interactive Paper Q&amp;A</span>
</div>
<div class="step-row">
    <div class="step-chip"><b>1. Upload</b><br>2–5 PDF or JSON files</div>
    <div class="step-chip"><b>2. Extract (A + B)</b><br>Parallel Gemini analysis</div>
    <div class="step-chip"><b>3. Compare</b><br>Matrix, Cards &amp; Charts</div>
    <div class="step-chip"><b>4. Export &amp; Ask</b><br>CSV, TXT, JSON &amp; Q&amp;A</div>
</div>
""",
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Project Overview")
    st.caption("Built with Python, Streamlit, PyMuPDF, pandas, and Google Gemini Free Tier.")
    st.divider()
    st.markdown("**Module A (Reader & Extractor)**")
    st.caption("Reads PDFs, cleans & chunks text, extracts Methodology and Datasets.")
    st.markdown("**Module B (Comparer & Presenter)**")
    st.caption("Extracts Results & Limitations, builds side-by-side matrix, AI summary, Q&A & exports.")
    st.divider()
    st.info("Anti-Hallucination Rule: Uses only text inside uploaded papers and writes 'Not mentioned' when missing.")

# Session State
for key, default in [
    ("comparison_df", None),
    ("summary_text", ""),
    ("papers_list", []),
    ("chunk_records", []),
    ("chat_history", []),
    ("last_elapsed", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def trim_references(text: str) -> str:
    """Removes the trailing References section so AI skips citation lists."""
    ref_pos = text.rfind("\nReferences\n")
    if ref_pos == -1:
        ref_pos = text.rfind("\nREFERENCES\n")
    if ref_pos > 5000:
        return text[:ref_pos]
    return text


def trim_for_results_and_limitations(text: str, max_chars: int = 22000) -> str:
    """Keeps start (Abstract/Intro) and end (Results/Limitations) within max_chars."""
    if len(text) <= max_chars:
        return text
    return text[:9000] + "\n\n[...middle section skipped...]\n\n" + text[-(max_chars - 9000):]


def process_pdf_full_pipeline(uploaded_file):
    """Runs Person A + Person B in parallel and returns (final_json, qa_chunks)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        temp_path = tmp.name

    try:
        raw_text = pdf_to_text(temp_path)
        if len(raw_text.strip()) < 100:
            st.warning(f"'{uploaded_file.name}' looks like a scanned image PDF with no readable text.")
            empty_json = {
                "title": uploaded_file.name,
                "year": "Not mentioned",
                "methodology": "Not mentioned",
                "datasets": [],
                "results": "Not mentioned",
                "limitations": ["Not mentioned"],
            }
            return empty_json, []

        cleaned_text = clean_text(raw_text)
        body_text = trim_references(cleaned_text)

        qa_chunks = make_chunks(body_text, chunk_size=12000, overlap=500)
        a_chunks = make_chunks(body_text[:24000], chunk_size=24000, overlap=0)
        b_input = trim_for_results_and_limitations(body_text)

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_a = executor.submit(extract_methodology_and_datasets, a_chunks)
            future_b = executor.submit(extract_results_and_limitations, b_input)
            extractions = future_a.result()
            b_data = future_b.result()

        paper_json = build_final_json(
            extractions,
            title=uploaded_file.name,
            year="Not mentioned",
        )
        paper_json["results"] = b_data["results"]
        paper_json["limitations"] = b_data["limitations"]

        if not validate_json(paper_json):
            raise ValueError(f"JSON validation failed for {uploaded_file.name}")

        chunk_pairs = [(uploaded_file.name, ch) for ch in qa_chunks]
        return paper_json, chunk_pairs
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def answer_question_from_papers(question: str, chunk_records: list) -> str:
    """Finds relevant chunks by keyword overlap and answers strictly from uploaded papers."""
    if not chunk_records:
        return "Please analyze papers first before asking a question."

    query_words = {w.lower().strip("?.,!") for w in question.split() if len(w) > 2}

    def score_chunk(item):
        _, chunk_text = item
        lower_chunk = chunk_text.lower()
        return sum(1 for word in query_words if word in lower_chunk)

    ranked = sorted(chunk_records, key=score_chunk, reverse=True)[:4]
    context_text = "\n\n---\n\n".join(
        f"[Source: {fname}]\n{txt[:3000]}" for fname, txt in ranked
    )

    qa_prompt = f"""
You are a research assistant. Answer the question using ONLY the paper excerpts below.
Mention which paper file supports your answer.
If the answer is not found in the excerpts, reply: "Not mentioned in the uploaded papers."

QUESTION: {question}

PAPER EXCERPTS:
{context_text}
"""
    return call_gemini(qa_prompt, json_mode=False)


def render_styled_matrix(df: pd.DataFrame) -> str:
    """Renders the pandas comparison table as a sleek, XSS-safe HTML table."""
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html = ""
    for field_name, row in df.iterrows():
        cells = f"<td class='field-cell'>{html.escape(str(field_name))}</td>"
        for val in row:
            text_val = str(val)
            if text_val == "Not mentioned":
                cells += "<td><span class='muted-pill'>Not mentioned</span></td>"
            else:
                cells += f"<td>{html.escape(text_val)}</td>"
        rows_html += f"<tr>{cells}</tr>"

    return (
        f"<div class='matrix-wrap'><table class='matrix-table'>"
        f"<thead><tr><th>Field</th>{headers}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table></div>"
    )


# Upload + Action Row
uploaded_files = st.file_uploader(
    "Upload Research Papers (PDF or JSON)",
    type=["pdf", "json"],
    accept_multiple_files=True,
)

c_btn, c_clear = st.columns([4, 1])
with c_btn:
    analyze_clicked = st.button("🚀 Analyze Papers", type="primary", use_container_width=True)
with c_clear:
    if st.button("🗑️ Clear", use_container_width=True):
        st.session_state.comparison_df = None
        st.session_state.summary_text = ""
        st.session_state.papers_list = []
        st.session_state.chunk_records = []
        st.session_state.chat_history = []
        st.session_state.last_elapsed = None
        st.rerun()

if analyze_clicked:
    if not uploaded_files:
        st.warning("Please upload at least one PDF or JSON file first.")
    else:
        papers = []
        all_chunks = []
        start_time = time.time()
        try:
            progress = st.progress(0)
            status_box = st.empty()

            for idx, file in enumerate(uploaded_files):
                status_box.info(f"Analyzing paper {idx + 1} of {len(uploaded_files)}: {file.name} ...")
                if file.name.lower().endswith(".json"):
                    data = json.load(file)
                    papers.append(data)
                    all_chunks.append((file.name, json.dumps(data, indent=2)))
                else:
                    paper_data, chunk_pairs = process_pdf_full_pipeline(file)
                    papers.append(paper_data)
                    all_chunks.extend(chunk_pairs)

                progress.progress((idx + 1) / len(uploaded_files))

            status_box.info("Building comparison matrix and writing AI summary...")
            st.session_state.papers_list = papers
            st.session_state.chunk_records = all_chunks
            st.session_state.comparison_df = build_comparison_table(papers)
            st.session_state.summary_text = generate_comparison_summary(papers)
            st.session_state.chat_history = []
            st.session_state.last_elapsed = time.time() - start_time
            status_box.empty()
            progress.empty()

            st.success(f"Done! Analyzed {len(papers)} paper(s) in {st.session_state.last_elapsed:.1f}s.")
        except Exception as err:
            st.error(f"Could not process files: {err}")

# Results Dashboard
if st.session_state.comparison_df is not None and not st.session_state.comparison_df.empty:
    total_datasets = sum(
        len([d for d in p.get("datasets", []) if str(d).strip() and d != "Not mentioned"])
        for p in st.session_state.papers_list
    )
    total_limitations = sum(
        len([l for l in p.get("limitations", []) if str(l).strip() and l != "Not mentioned"])
        for p in st.session_state.papers_list
    )
    speed_text = f"{st.session_state.last_elapsed:.1f}s" if st.session_state.last_elapsed else "Ready"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"<div class='kpi-card'><div class='kpi-label'>Papers Analyzed</div><div class='kpi-value'>{len(st.session_state.papers_list)}</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='kpi-card'><div class='kpi-label'>Datasets Found</div><div class='kpi-value'>{total_datasets}</div></div>", unsafe_allow_html=True)
    k3.markdown(f"<div class='kpi-card'><div class='kpi-label'>Limitations Found</div><div class='kpi-value'>{total_limitations}</div></div>", unsafe_allow_html=True)
    k4.markdown(f"<div class='kpi-card'><div class='kpi-label'>Run Time</div><div class='kpi-value'>{speed_text}</div></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Comparison Matrix",
            "📄 Paper Detail Cards",
            "🧠 AI Summary & Export",
            "💬 Ask a Question (Q&A)",
        ]
    )

    with tab1:
        st.subheader("Side-by-Side Comparison Matrix")
        st.markdown(render_styled_matrix(st.session_state.comparison_df), unsafe_allow_html=True)

    with tab2:
        st.subheader("Paper-by-Paper Breakdown")
        for idx, paper in enumerate(st.session_state.papers_list, start=1):
            title = html.escape(format_text_field(paper.get("title")))
            year = html.escape(format_text_field(paper.get("year")))
            methodology = html.escape(format_text_field(paper.get("methodology")))
            results = html.escape(format_text_field(paper.get("results")))

            raw_datasets = paper.get("datasets", [])
            if isinstance(raw_datasets, list) and any(str(d).strip() for d in raw_datasets):
                ds_html = "".join(
                    f"<span class='tag-chip'>{html.escape(str(d))}</span>"
                    for d in raw_datasets
                    if str(d).strip()
                )
            else:
                ds_html = "<span class='muted-pill'>Not mentioned</span>"

            raw_lims = paper.get("limitations", ["Not mentioned"])
            if not isinstance(raw_lims, list) or not raw_lims:
                raw_lims = ["Not mentioned"]
            lim_items = "".join(f"<li>{html.escape(str(l))}</li>" for l in raw_lims)

            card_html = (
                f"<div class='paper-box'>"
                f"<div class='paper-header'>"
                f"<div class='paper-title'>Paper {idx}: {title}</div>"
                f"<span class='year-badge'>Year: {year}</span>"
                f"</div>"
                f"<div class='section-label'>Datasets Used</div><div>{ds_html}</div>"
                f"<div class='section-label'>Methodology</div><div>{methodology}</div>"
                f"<div class='section-label'>Key Results</div><div>{results}</div>"
                f"<div class='section-label'>Limitations</div><ul style='margin:0.2rem 0 0 1.2rem;'>{lim_items}</ul>"
                f"</div>"
            )
            st.markdown(card_html, unsafe_allow_html=True)

    with tab3:
        col_sum, col_chart = st.columns([3, 2])
        with col_sum:
            st.subheader("AI Comparison Summary")
            st.markdown("<div class='summary-panel'>", unsafe_allow_html=True)
            st.markdown(st.session_state.summary_text)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_chart:
            st.subheader("Extraction Count per Paper")
            chart_rows = []
            for idx, p in enumerate(st.session_state.papers_list, start=1):
                ds_count = len([d for d in p.get("datasets", []) if str(d).strip() and d != "Not mentioned"])
                lim_count = len([l for l in p.get("limitations", []) if str(l).strip() and l != "Not mentioned"])
                chart_rows.append({"Paper": f"Paper {idx}", "Datasets": ds_count, "Limitations": lim_count})
            chart_df = pd.DataFrame(chart_rows).set_index("Paper")
            st.bar_chart(chart_df)

        st.divider()
        st.subheader("Export Results")
        d1, d2, d3 = st.columns(3)

        with d1:
            csv_data = st.session_state.comparison_df.to_csv().encode("utf-8")
            st.download_button(
                label="⬇️ Download Table (CSV)",
                data=csv_data,
                file_name="paper_comparison_table.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with d2:
            summary_bytes = st.session_state.summary_text.encode("utf-8")
            st.download_button(
                label="⬇️ Download Summary (TXT)",
                data=summary_bytes,
                file_name="comparison_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with d3:
            merged_json = json.dumps(st.session_state.papers_list, indent=2).encode("utf-8")
            st.download_button(
                label="⬇️ Download Merged JSON",
                data=merged_json,
                file_name="merged_papers.json",
                mime="application/json",
                use_container_width=True,
            )

    with tab4:
        st.subheader("Ask a Question About These Papers")
        st.caption("Click a quick question below or type your own:")

        q1, q2, q3 = st.columns(3)
        quick_q = None
        if q1.button("🏆 Which paper got the best results?", use_container_width=True):
            quick_q = "Which paper achieved the best performance or results? Give exact metrics."
        if q2.button("🗂️ What datasets were used?", use_container_width=True):
            quick_q = "What datasets were used across the uploaded papers?"
        if q3.button("⚠️ What are the common limitations?", use_container_width=True):
            quick_q = "What are the main limitations mentioned in these papers?"

        typed_q = st.chat_input("Ask anything about the uploaded papers...")
        active_q = quick_q or typed_q

        if active_q:
            with st.spinner("Searching paper chunks and generating answer..."):
                reply = answer_question_from_papers(active_q, st.session_state.chunk_records)
                st.session_state.chat_history.append((active_q, reply))

        for q_text, a_text in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(q_text)
            with st.chat_message("assistant"):
                st.markdown(a_text)
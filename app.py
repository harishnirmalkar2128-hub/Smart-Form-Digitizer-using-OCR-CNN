# app.py
import html
import streamlit as st
import pandas as pd
from pipeline import process_form, validate_results
from config import CONFIDENCE_THRESHOLD
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Form Digitizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom SaaS Styling (Injected CSS)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg-page: #F8FAFC;
        --bg-card: #FFFFFF;
        --primary: #4F46E5;
        --primary-hover: #4338CA;
        --text-main: #1E293B;
        --text-muted: #64748B;
        --border-subtle: #E2E8F0;
        --shadow-card: 0 4px 20px -2px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    /* Enforce clean light theme & typography globally */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--bg-page) !important;
        color: var(--text-main) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color-scheme: light !important;
    }

    /* Remove default Streamlit header, hamburger menu, sidebar & footer */
    #MainMenu,
    footer,
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* Remove default top padding and constrain max SaaS container width */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1280px !important;
        margin: 0 auto !important;
    }

    /* Typography defaults (preserve Material icon spans) */
    h1, h2, h3, h4, p, label, div, span:not([data-testid="stIconMaterial"]):not([class*="material"]) {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    }

    /* Custom SaaS Header Banner */
    .saas-header {
        background: #FFFFFF;
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.5rem;
        box-shadow: var(--shadow-card);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .saas-header-left {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .saas-logo {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28);
        flex-shrink: 0;
    }
    .saas-title {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        color: #1E293B !important;
        letter-spacing: -0.02em;
        line-height: 1.2 !important;
    }
    .saas-subtitle {
        margin: 0.2rem 0 0 0 !important;
        font-size: 0.9rem !important;
        font-weight: 400 !important;
        color: #64748B !important;
    }
    .saas-header-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background-color: #EEF2FF;
        color: #4F46E5;
        border: 1px solid #C7D2FE;
        border-radius: 9999px;
        padding: 0.35rem 0.85rem;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .saas-header-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #4F46E5;
        display: inline-block;
    }

    /* Floating Card Styling for st.container(border=True) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        box-shadow: var(--shadow-card) !important;
        padding: 1.35rem 1.5rem !important;
        margin-bottom: 1.25rem !important;
    }

    /* Card Section Header */
    .card-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.85rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1E293B;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .card-caption {
        font-size: 0.82rem;
        color: #64748B;
        margin: 0.15rem 0 0 0;
    }
    .pill-neutral {
        background-color: #F1F5F9;
        color: #475569;
        border-radius: 9999px;
        padding: 0.25rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Dashed-border Dropzone for st.file_uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 2px dashed #CBD5E1 !important;
        border-radius: 12px !important;
        padding: 1.75rem 1.25rem !important;
        transition: border-color 0.2s ease, background-color 0.2s ease !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #4F46E5 !important;
        background-color: #EEF2FF !important;
    }
    [data-testid="stFileUploaderDropzone"] div,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small {
        color: #475569 !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span {
        display: none !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #FFFFFF !important;
        color: #4F46E5 !important;
        border: 1px solid #C7D2FE !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.35rem 0.9rem !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #4F46E5 !important;
        color: #FFFFFF !important;
        border-color: #4F46E5 !important;
    }

    /* Uploaded file info pill */
    .file-pill {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.6rem 0.9rem;
        margin: 0.75rem 0 0.9rem 0;
        font-size: 0.83rem;
        color: #1E293B;
    }
    .file-pill-name {
        font-weight: 600;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        max-width: 72%;
    }
    .file-pill-size {
        color: #64748B;
        font-weight: 500;
        font-size: 0.78rem;
    }

    /* Primary Indigo "Process Form" Button */
    div.stButton > button,
    div.stButton > button[kind="primary"] {
        width: 100% !important;
        background-color: #4F46E5 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.25rem !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25) !important;
        transition: background-color 0.2s ease, transform 0.15s ease, box-shadow 0.2s ease !important;
    }
    div.stButton > button:hover:not(:disabled),
    div.stButton > button[kind="primary"]:hover:not(:disabled) {
        background-color: #4338CA !important;
        color: #FFFFFF !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 18px rgba(79, 70, 229, 0.35) !important;
    }
    div.stButton > button:active:not(:disabled) {
        transform: translateY(0px) !important;
    }
    div.stButton > button:disabled {
        background-color: #CBD5E1 !important;
        color: #FFFFFF !important;
        box-shadow: none !important;
        cursor: not-allowed !important;
    }

    /* Distinct "Download CSV" Export Button (Soft Success Green) */
    [data-testid="stDownloadButton"] > button {
        background-color: #059669 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.7rem 1.5rem !important;
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.22) !important;
        transition: background-color 0.2s ease, transform 0.15s ease, box-shadow 0.2s ease !important;
        width: 100% !important;
    }
    [data-testid="stDownloadButton"] > button:hover {
        background-color: #047857 !important;
        color: #FFFFFF !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 8px 18px rgba(5, 150, 105, 0.32) !important;
    }

    /* Processed Image Container Polish */
    [data-testid="stImage"] img {
        border-radius: 10px !important;
        border: 1px solid #E2E8F0 !important;
    }

    /* Extracted Fields Table with Status Badges */
    .results-table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
    }
    .results-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
        text-align: left;
    }
    .results-table thead {
        background-color: #F8FAFC;
        border-bottom: 1px solid #E2E8F0;
    }
    .results-table th {
        padding: 0.75rem 1rem;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
    }
    .results-table td {
        padding: 0.85rem 1rem;
        border-bottom: 1px solid #F1F5F9;
        color: #1E293B;
        vertical-align: middle;
    }
    .results-table tbody tr:last-child td {
        border-bottom: none;
    }
    .results-table tbody tr:hover {
        background-color: #F8FAFC;
    }
    .field-name {
        font-weight: 600;
        color: #1E293B;
        text-transform: capitalize;
    }
    .field-value {
        font-family: 'Inter', monospace;
        color: #0F172A;
        font-weight: 500;
    }
    .conf-wrap {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .conf-bar-bg {
        width: 56px;
        height: 6px;
        background-color: #E2E8F0;
        border-radius: 9999px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 9999px;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.76rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .badge-ok {
        background-color: #D1FAE5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .badge-review {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    .badge-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }
    .badge-ok .badge-dot { background-color: #059669; }
    .badge-review .badge-dot { background-color: #DC2626; }

    /* Manual Review Text Inputs */
    [data-testid="stTextInput"] label p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: #334155 !important;
    }
    [data-testid="stTextInput"] input {
        background-color: #F8FAFC !important;
        color: #1E293B !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        padding: 0.6rem 0.85rem !important;
        font-size: 0.92rem !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease !important;
    }
    [data-testid="stTextInput"] input:focus {
        background-color: #FFFFFF !important;
        border-color: #4F46E5 !important;
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14) !important;
    }

    /* Empty State Card */
    .empty-state {
        text-align: center;
        padding: 3rem 1.5rem;
        color: #64748B;
    }
    .empty-icon {
        width: 56px;
        height: 56px;
        margin: 0 auto 1rem auto;
        border-radius: 14px;
        background-color: #EEF2FF;
        color: #4F46E5;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
    }
    .empty-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1E293B;
        margin-bottom: 0.35rem;
    }
    .empty-desc {
        font-size: 0.88rem;
        color: #64748B;
        max-width: 420px;
        margin: 0 auto 1.25rem auto;
        line-height: 1.5;
    }
    .step-pills {
        display: flex;
        justify-content: center;
        gap: 0.6rem;
        flex-wrap: wrap;
    }
    .step-pill {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 9999px;
        padding: 0.3rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 500;
        color: #475569;
    }

    /* Helper Guide List inside Left Column */
    .pipeline-info {
        margin-top: 1.15rem;
        padding-top: 1rem;
        border-top: 1px solid #F1F5F9;
        font-size: 0.82rem;
        color: #64748B;
        line-height: 1.55;
    }
    .pipeline-info strong {
        color: #334155;
    }

    /* Expander Styling */
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: var(--shadow-card) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Custom Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="saas-header">
        <div class="saas-header-left">
            <div class="saas-logo">📄</div>
            <div>
                <h1 class="saas-title">Smart Form Digitizer</h1>
                <p class="saas-subtitle">AI-powered OCR &amp; Handwriting Recognition</p>
            </div>
        </div>
        <div class="saas-header-badge">
            <span class="saas-header-dot"></span>
            Confidence Threshold: {:.0%}
        </div>
    </div>
    """.format(CONFIDENCE_THRESHOLD),
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main 2-Column Workspace (Left: Upload, Right: Results)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1, 1.55], gap="large")

with left_col:
    with st.container(border=True, key="upload_card"):
        st.markdown(
            """
            <div class="card-header">
                <div>
                    <p class="card-title">Upload Form</p>
                    <p class="card-caption">Drop a scanned or photographed form image</p>
                </div>
                <span class="pill-neutral">PNG / JPG</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        form_file = st.file_uploader(
            "Upload Filled Form Image",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )

        if form_file:
            # Save temporary file
            with open("temp_form.png", "wb") as f:
                f.write(form_file.getbuffer())

            # Clear cached results if a different file is uploaded
            file_sig = f"{form_file.name}_{form_file.size}"
            if st.session_state.get("processed_file_sig") != file_sig:
                st.session_state.pop("results", None)
                st.session_state.pop("aligned", None)
                st.session_state.pop("crops", None)
                for k in list(st.session_state.keys()):
                    if k.startswith("input_"):
                        st.session_state.pop(k, None)

            file_kb = form_file.size / 1024
            st.markdown(
                f"""
                <div class="file-pill">
                    <span class="file-pill-name">📎 {html.escape(form_file.name)}</span>
                    <span class="file-pill-size">{file_kb:.1f} KB</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Process Form", type="primary", width="stretch"):
                with st.spinner("Processing..."):
                    # Template ki ab zaroorat nahi hai
                    results, aligned, crops = process_form("temp_form.png")
                    results = validate_results(results)
                    for k in list(st.session_state.keys()):
                        if k.startswith("input_"):
                            st.session_state.pop(k, None)
                    st.session_state["results"] = results
                    st.session_state["aligned"] = aligned
                    st.session_state["crops"] = crops
                    st.session_state["processed_file_sig"] = file_sig
        else:
            st.session_state.pop("results", None)
            st.session_state.pop("aligned", None)
            st.session_state.pop("crops", None)
            st.session_state.pop("processed_file_sig", None)
            st.button("Process Form", type="primary", width="stretch", disabled=True)

        st.markdown(
            f"""
            <div class="pipeline-info">
                <strong>How it works:</strong><br>
                1. Auto-deskews &amp; aligns uploaded form.<br>
                2. Detects fields and runs EasyOCR + Digit CNN.<br>
                3. Flags entries below <strong>{CONFIDENCE_THRESHOLD:.0%}</strong> confidence or failing validation rules.
            </div>
            """,
            unsafe_allow_html=True,
        )

# Retrieve persisted pipeline outputs for the active uploaded file
results = st.session_state.get("results")
aligned = st.session_state.get("aligned")
crops = st.session_state.get("crops")

with right_col:
    if form_file and "results" in st.session_state and st.session_state["results"] is not None:
        results = st.session_state["results"]
        aligned = st.session_state["aligned"]
        crops = st.session_state["crops"]

        # Processed Form Image Card
        with st.container(border=True, key="image_card"):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<p class="card-title">Processed Form</p>'
                '<p class="card-caption">Preprocessed, deskewed &amp; aligned document view</p>'
                '</div>'
                '<span class="pill-neutral">Aligned</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.image(aligned, channels="BGR", width="stretch")

        # Extracted Fields Card
        with st.container(border=True, key="results_card"):
            rows = []
            ok_count = 0
            review_count = 0
            for field, info in results.items():
                flag = "🔴 Review" if info["flagged"] else "🟢 OK"
                if info["flagged"]:
                    review_count += 1
                else:
                    ok_count += 1
                rows.append({
                    "Field": field,
                    "Value": info["value"],
                    "Confidence": f"{info['confidence']:.2%}",
                    "Status": flag,
                })
            df = pd.DataFrame(rows)

            st.markdown(
                f'<div class="card-header">'
                f'<div>'
                f'<p class="card-title">Extracted Fields</p>'
                f'<p class="card-caption">Automated field detection &amp; validation results</p>'
                f'</div>'
                f'<div style="display:flex; gap:0.4rem;">'
                f'<span class="badge badge-ok"><span class="badge-dot"></span>{ok_count} OK</span>'
                f'<span class="badge badge-review"><span class="badge-dot"></span>{review_count} Review</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Build clean single-line HTML rows (no blank lines/indents so CommonMark never parses them as code blocks)
            table_rows_html = []
            for field, info in results.items():
                field_esc = html.escape(field.replace("_", " "))
                val_raw = info["value"] if str(info["value"]).strip() else "—"
                val_esc = html.escape(str(val_raw))
                conf_pct = max(0.0, min(100.0, info["confidence"] * 100.0))
                conf_str = f"{info['confidence']:.2%}"
                bar_color = "#DC2626" if info["flagged"] else "#059669"

                if info["flagged"]:
                    badge_html = '<span class="badge badge-review"><span class="badge-dot"></span>Review</span>'
                else:
                    badge_html = '<span class="badge badge-ok"><span class="badge-dot"></span>OK</span>'

                table_rows_html.append(
                    f'<tr>'
                    f'<td class="field-name">{field_esc}</td>'
                    f'<td class="field-value">{val_esc}</td>'
                    f'<td><div class="conf-wrap">'
                    f'<div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{conf_pct:.1f}%; background-color:{bar_color};"></div></div>'
                    f'<span>{conf_str}</span>'
                    f'</div></td>'
                    f'<td>{badge_html}</td>'
                    f'</tr>'
                )

            st.markdown(
                f'<div class="results-table-wrap">'
                f'<table class="results-table">'
                f'<thead><tr><th>Field</th><th>Value</th><th>Confidence</th><th>Status</th></tr></thead>'
                f'<tbody>{"".join(table_rows_html)}</tbody>'
                f'</table>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Manual Review & Export Card (inside right_col)
        with st.container(border=True, key="manual_review_card"):
            st.markdown(
                '<div class="card-header">'
                '<div>'
                '<p class="card-title">Manual Review</p>'
                '<p class="card-caption">Verify or edit any extracted values before exporting to CSV</p>'
                '</div>'
                '<span class="pill-neutral">Human-in-the-Loop</span>'
                '</div>',
                unsafe_allow_html=True,
            )

            corrected = {}
            grid_cols = st.columns(2, gap="medium")
            for idx, (field, info) in enumerate(results.items()):
                with grid_cols[idx % 2]:
                    status_tag = "⚠️ Needs Review" if info["flagged"] else "✅ OK"
                    corrected[field] = st.text_input(
                        f"{field.capitalize()} (Conf: {info['confidence']:.2%}) · {status_tag}",
                        value=info["value"],
                        key=f"input_{field}",
                    )

            # Export Section
            export_df = pd.DataFrame([corrected])
            csv = export_df.to_csv(index=False).encode("utf-8")

            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
            _, export_col = st.columns([1.4, 1])
            with export_col:
                st.download_button(
                    label="⬇️ Download CSV",
                    data=csv,
                    file_name="form_result.csv",
                    mime="text/csv",
                    width="stretch",
                )

        # Display cropped fields
        with st.expander("Check Cropped Fields (Debug)"):
            cols = st.columns(4)
            for i, (name, crop) in enumerate(crops.items()):
                with cols[i % 4]:
                    st.image(crop, caption=name, channels="BGR", width="stretch")
    else:
        with st.container(border=True, key="empty_results_card"):
            empty_title = "Ready to Process" if form_file else "No Form Uploaded Yet"
            empty_desc = (
                "Your form is uploaded and ready. Click <strong>Process Form</strong> on the left to run OCR extraction and validation."
                if form_file
                else "Upload a filled form image on the left to inspect the aligned document, extracted fields, and confidence scores."
            )
            st.markdown(
                f'<div class="empty-state">'
                f'<div class="empty-icon">✨</div>'
                f'<div class="empty-title">{empty_title}</div>'
                f'<div class="empty-desc">{empty_desc}</div>'
                f'<div class="step-pills">'
                f'<span class="step-pill">1. Upload Image</span>'
                f'<span class="step-pill">2. Run OCR &amp; CNN</span>'
                f'<span class="step-pill">3. Review &amp; Export CSV</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

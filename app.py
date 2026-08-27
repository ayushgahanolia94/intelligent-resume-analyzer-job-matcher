"""
app.py
------
AI-Powered Resume-Job Matcher
Main Streamlit application entry point.

Combines PDF parsing, sentence transformer embeddings, cosine similarity,
and skill gap analysis to produce actionable match insights.
"""

import streamlit as st
import pandas as pd
import numpy as np
import time

from utils.pdf_parser import extract_text_from_pdf
from utils.embeddings import load_model, MODEL_NAME
from utils.skill_extractor import extract_skills, get_skill_gaps, categorize_skills
from utils.matcher import compute_match_score, interpret_score, generate_suggestions


# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="Resume-Job Matcher | AI Powered",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ─── Custom CSS ───────────────────────────────────────────────────────────────

def inject_custom_css():
    st.markdown("""
    <style>
    /* ── Import Google Fonts ─────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    /* ── Global Reset ────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Page Background ─────────────────────────────── */
    .stApp {
        background: linear-gradient(135deg, #0F0F1A 0%, #1A1A2E 50%, #16213E 100%);
        min-height: 100vh;
    }

    /* ── Hero Header ─────────────────────────────────── */
    .hero-header {
        text-align: center;
        padding: 3rem 1rem 2rem;
        margin-bottom: 1rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.4);
        border-radius: 100px;
        padding: 0.35rem 1.1rem;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #A5B4FC;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.2rem, 5vw, 3.6rem);
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 0.8rem;
        background: linear-gradient(135deg, #FFFFFF 0%, #A5B4FC 50%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
        max-width: 560px;
        margin: 0 auto;
        line-height: 1.65;
    }

    /* ── Divider ─────────────────────────────────────── */
    .section-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(99, 102, 241, 0.3), transparent);
        margin: 2rem 0;
    }

    /* ── Glass Cards ─────────────────────────────────── */
    .glass-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.75rem;
        backdrop-filter: blur(12px);
        margin-bottom: 1.25rem;
    }
    .glass-card-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.5rem;
    }

    /* ── Score Card ──────────────────────────────────── */
    .score-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(139, 92, 246, 0.1));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 2.5rem 2rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .score-number {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 5rem;
        font-weight: 700;
        line-height: 1;
        margin-bottom: 0.3rem;
    }
    .score-label {
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .score-description {
        font-size: 0.88rem;
        color: #94A3B8;
        line-height: 1.6;
        max-width: 340px;
        margin: 0 auto;
    }

    /* ── Metric Pills ─────────────────────────────────── */
    .metric-row {
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-top: 1.5rem;
        justify-content: center;
    }
    .metric-pill {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 0.6rem 1.2rem;
        text-align: center;
        min-width: 120px;
    }
    .metric-pill-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        color: #A5B4FC;
    }
    .metric-pill-label {
        font-size: 0.72rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.15rem;
    }

    /* ── Section Headers ─────────────────────────────── */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 1.1rem;
    }
    .section-header-text {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.05rem;
        font-weight: 600;
        color: #E2E8F0;
        margin: 0;
    }
    .section-count-badge {
        background: rgba(99, 102, 241, 0.2);
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-radius: 100px;
        padding: 0.15rem 0.65rem;
        font-size: 0.72rem;
        font-weight: 600;
        color: #A5B4FC;
    }

    /* ── Skill Tags ──────────────────────────────────── */
    .skill-tags-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.25rem;
    }
    .skill-tag-match {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #6EE7B7;
        border-radius: 8px;
        padding: 0.3rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .skill-tag-missing {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.3);
        color: #FCA5A5;
        border-radius: 8px;
        padding: 0.3rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .skill-tag-neutral {
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.25);
        color: #A5B4FC;
        border-radius: 8px;
        padding: 0.3rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* ── Suggestion Cards ────────────────────────────── */
    .suggestion-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.07);
        border-left: 3px solid #6366F1;
        border-radius: 0 12px 12px 0;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .suggestion-card.priority-high {
        border-left-color: #EF4444;
    }
    .suggestion-card.priority-medium {
        border-left-color: #F59E0B;
    }
    .suggestion-card.priority-low {
        border-left-color: #10B981;
    }
    .suggestion-category {
        font-size: 0.82rem;
        font-weight: 600;
        color: #CBD5E1;
        margin-bottom: 0.35rem;
    }
    .suggestion-priority-badge {
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.12rem 0.55rem;
        border-radius: 100px;
        margin-left: 0.5rem;
        vertical-align: middle;
    }
    .badge-high { background: rgba(239,68,68,0.15); color: #FCA5A5; }
    .badge-medium { background: rgba(245,158,11,0.15); color: #FCD34D; }
    .badge-low { background: rgba(16,185,129,0.15); color: #6EE7B7; }
    .suggestion-text {
        font-size: 0.88rem;
        color: #94A3B8;
        line-height: 1.65;
    }
    .suggestion-text strong { color: #C7D2FE; }

    /* ── Resume Text Preview ─────────────────────────── */
    .resume-preview {
        background: rgba(0,0,0,0.3);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 1rem 1.25rem;
        font-size: 0.8rem;
        color: #64748B;
        line-height: 1.7;
        max-height: 200px;
        overflow-y: auto;
        white-space: pre-wrap;
        font-family: 'Inter', monospace;
    }

    /* ── Progress Bar ─────────────────────────────────── */
    .custom-progress-bg {
        background: rgba(255,255,255,0.06);
        border-radius: 100px;
        height: 8px;
        overflow: hidden;
        margin: 0.6rem 0;
    }
    .custom-progress-fill {
        height: 100%;
        border-radius: 100px;
        transition: width 0.6s ease;
    }

    /* ── Upload Zone Override ────────────────────────── */
    [data-testid="stFileUploader"] {
        background: rgba(99, 102, 241, 0.05);
        border: 2px dashed rgba(99, 102, 241, 0.3);
        border-radius: 14px;
        padding: 1rem;
        transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(99, 102, 241, 0.6);
    }

    /* ── Text Area Override ──────────────────────────── */
    textarea {
        background: rgba(0,0,0,0.3) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 12px !important;
        color: #E2E8F0 !important;
        font-size: 0.88rem !important;
    }
    textarea:focus {
        border-color: rgba(99, 102, 241, 0.6) !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15) !important;
    }

    /* ── Button Override ─────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #6366F1, #8B5CF6) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.65rem 2rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.02em !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45) !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
    }

    /* ── Expander Override ───────────────────────────── */
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 10px !important;
        color: #CBD5E1 !important;
    }

    /* ── Scrollbar ───────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: rgba(255,255,255,0.02); }
    ::-webkit-scrollbar-thumb { background: rgba(99, 102, 241, 0.3); border-radius: 3px; }

    /* ── Category Label ──────────────────────────────── */
    .category-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #475569;
        margin-top: 0.85rem;
        margin-bottom: 0.35rem;
    }

    /* ── Footer ──────────────────────────────────────── */
    .app-footer {
        text-align: center;
        padding: 2rem 1rem 3rem;
        color: #334155;
        font-size: 0.8rem;
    }

    /* ── Hide Streamlit Branding ─────────────────────── */
    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)


# ─── UI Components ────────────────────────────────────────────────────────────

def render_hero():
    st.markdown("""
    <div class="hero-header">
        <div class="hero-badge">🤖 &nbsp; NLP · Sentence Transformers · Cosine Similarity</div>
        <h1 class="hero-title">AI Resume–Job Matcher</h1>
        <p class="hero-subtitle">
            Upload your resume and paste a job description. Our model generates semantic 
            embeddings to compute how well your profile matches the role — with skills 
            analysis and improvement recommendations.
        </p>
    </div>
    <div class="section-divider"></div>
    """, unsafe_allow_html=True)


def render_skill_tags(skills: set, tag_class: str = "skill-tag-neutral") -> str:
    if not skills:
        return "<span style='color:#475569; font-size:0.82rem;'>None detected</span>"
    tags = "".join(
        f'<span class="{tag_class}">{s}</span>'
        for s in sorted(skills)
    )
    return f'<div class="skill-tags-container">{tags}</div>'


def render_progress_bar(value: float, color: str = "#6366F1") -> str:
    pct = round(value * 100, 1)
    return f"""
    <div class="custom-progress-bg">
        <div class="custom-progress-fill" style="width:{pct}%; background:{color};"></div>
    </div>
    <div style="font-size:0.75rem; color:#64748B; text-align:right; margin-top:2px;">{pct}%</div>
    """


def render_score_card(score: float, label: str, color: str, description: str):
    st.markdown(f"""
    <div class="score-card">
        <div class="score-number" style="color:{color};">{score:.0f}<span style="font-size:2rem;">%</span></div>
        <div class="score-label" style="color:{color};">{label}</div>
        <div class="score-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def render_suggestion(suggestion: dict):
    priority = suggestion.get("priority", "Low").lower()
    priority_class = f"priority-{priority}"
    badge_class = f"badge-{priority}"
    text = suggestion["suggestion"]
    # Bold markdown → HTML
    import re
    text_html = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    st.markdown(f"""
    <div class="suggestion-card {priority_class}">
        <div class="suggestion-category">
            {suggestion['category']}
            <span class="suggestion-priority-badge {badge_class}">{suggestion['priority']}</span>
        </div>
        <div class="suggestion-text">{text_html}</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Main Application ─────────────────────────────────────────────────────────

def main():
    inject_custom_css()
    render_hero()

    # ── Load Model ──────────────────────────────────────────────────────────
    with st.spinner("Loading AI model (first run downloads ~25MB)…"):
        try:
            model = load_model(MODEL_NAME)
        except RuntimeError as e:
            st.error(f"❌ Model loading failed: {str(e)}")
            st.stop()

    # ── Input Section ────────────────────────────────────────────────────────
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown('<div class="glass-card-title">📄 &nbsp; Resume Upload</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            label="Drop your resume PDF here",
            type=["pdf"],
            help="Upload a PDF resume. Scanned/image PDFs may not extract correctly.",
            label_visibility="collapsed",
        )
        if uploaded_file:
            st.markdown(
                f'<div style="font-size:0.8rem; color:#10B981; margin-top:0.5rem;">'
                f'✓ &nbsp; <strong>{uploaded_file.name}</strong> ready</div>',
                unsafe_allow_html=True
            )

    with col_right:
        st.markdown('<div class="glass-card-title">💼 &nbsp; Job Description</div>', unsafe_allow_html=True)
        job_description = st.text_area(
            label="Paste the job description",
            placeholder="Paste the full job description here — including responsibilities, requirements, and nice-to-haves...",
            height=180,
            label_visibility="collapsed",
        )

    # ── Analyze Button ───────────────────────────────────────────────────────
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        analyze_clicked = st.button("🚀 &nbsp; Analyze Match", use_container_width=True)

    # ── Validation & Analysis ────────────────────────────────────────────────
    if analyze_clicked:
        if not uploaded_file:
            st.warning("⚠️ Please upload a resume PDF first.")
            st.stop()
        if not job_description or len(job_description.strip()) < 50:
            st.warning("⚠️ Please paste a job description (at least 50 characters).")
            st.stop()

        # Extract resume text
        with st.spinner("📄 Extracting text from PDF…"):
            try:
                resume_text = extract_text_from_pdf(uploaded_file)
            except ValueError as e:
                st.error(f"❌ PDF Error: {str(e)}")
                st.stop()

        if len(resume_text.strip()) < 100:
            st.error(
                "❌ Too little text extracted from the PDF. "
                "The file may be image-based or password-protected."
            )
            st.stop()

        # Extract skills
        with st.spinner("🔍 Extracting skills…"):
            resume_skills = extract_skills(resume_text)
            job_skills = extract_skills(job_description)
            matching_skills, missing_skills = get_skill_gaps(resume_skills, job_skills)

        # Generate embeddings & score
        with st.spinner("🧠 Generating semantic embeddings and computing similarity…"):
            match_result = compute_match_score(
                resume_text,
                job_description,
                model,
                resume_skills=resume_skills,
                job_skills=job_skills,
            )

        overall_score = match_result["overall_score"]
        semantic_sim = match_result["semantic_similarity"]
        skill_coverage = match_result["skill_coverage"]
        label, color, description = interpret_score(overall_score)

        # Generate suggestions
        suggestions = generate_suggestions(
            resume_text, job_description,
            matching_skills, missing_skills, overall_score
        )

        # ─────────────────────────────────────────────────────────────────────
        # RESULTS SECTION
        # ─────────────────────────────────────────────────────────────────────

        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='text-align:center; font-family:Space Grotesk,sans-serif; "
            "font-size:0.75rem; font-weight:600; letter-spacing:0.12em; "
            "text-transform:uppercase; color:#475569; margin-bottom:1.5rem;'>"
            "ANALYSIS RESULTS</div>",
            unsafe_allow_html=True
        )

        # ── Row 1: Score Card + Metrics ──────────────────────────────────────
        score_col, metrics_col = st.columns([1, 1.2], gap="large")

        with score_col:
            render_score_card(overall_score, label, color, description)

            # Metric pills
            st.markdown(f"""
            <div class="metric-row">
                <div class="metric-pill">
                    <div class="metric-pill-value">{round(semantic_sim * 100, 1)}%</div>
                    <div class="metric-pill-label">Semantic Sim</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-pill-value">{round(skill_coverage * 100, 1)}%</div>
                    <div class="metric-pill-label">Skill Match</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-pill-value">{len(matching_skills)}</div>
                    <div class="metric-pill-label">Matched Skills</div>
                </div>
                <div class="metric-pill">
                    <div class="metric-pill-value">{len(missing_skills)}</div>
                    <div class="metric-pill-label">Gaps Found</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with metrics_col:
            # Score breakdown bars
            st.markdown("""
            <div class="glass-card">
                <div class="glass-card-title">Score Breakdown</div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-top:0.75rem;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.82rem; color:#CBD5E1;">Overall Match</span>
                </div>
                {render_progress_bar(overall_score / 100, color)}
                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:0.85rem;">
                    <span style="font-size:0.82rem; color:#CBD5E1;">Semantic Similarity <span style='color:#475569;'>(70% weight)</span></span>
                </div>
                {render_progress_bar(semantic_sim, "#6366F1")}
                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:0.85rem;">
                    <span style="font-size:0.82rem; color:#CBD5E1;">Skill Coverage <span style='color:#475569;'>(30% weight)</span></span>
                </div>
                {render_progress_bar(skill_coverage, "#8B5CF6")}
            </div>
            """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Model info card
            st.markdown(f"""
            <div class="glass-card" style="margin-top:0; padding:1rem 1.25rem;">
                <div class="glass-card-title">Model Info</div>
                <table style="width:100%; font-size:0.8rem; color:#64748B; border-collapse:collapse; margin-top:0.5rem;">
                    <tr><td style="padding:0.2rem 0; color:#94A3B8;">Model</td><td style="text-align:right; color:#A5B4FC;">all-MiniLM-L6-v2</td></tr>
                    <tr><td style="padding:0.2rem 0; color:#94A3B8;">Embedding Dim</td><td style="text-align:right; color:#A5B4FC;">384</td></tr>
                    <tr><td style="padding:0.2rem 0; color:#94A3B8;">Metric</td><td style="text-align:right; color:#A5B4FC;">Cosine Similarity</td></tr>
                    <tr><td style="padding:0.2rem 0; color:#94A3B8;">Resume Skills</td><td style="text-align:right; color:#A5B4FC;">{len(resume_skills)}</td></tr>
                    <tr><td style="padding:0.2rem 0; color:#94A3B8;">JD Skills</td><td style="text-align:right; color:#A5B4FC;">{len(job_skills)}</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        # ── Row 2: Skills Analysis ────────────────────────────────────────────
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        skills_left, skills_right = st.columns(2, gap="large")

        with skills_left:
            # Matching skills
            st.markdown(f"""
            <div class="glass-card">
                <div class="section-header">
                    <div class="section-header-text">✅ Matching Skills</div>
                    <span class="section-count-badge">{len(matching_skills)}</span>
                </div>
                {render_skill_tags(matching_skills, "skill-tag-match")}
            </div>
            """, unsafe_allow_html=True)

            # Resume skills (all)
            with st.expander(f"📋 All Resume Skills ({len(resume_skills)})"):
                resume_categorized = categorize_skills(resume_skills)
                for category, skills_list in resume_categorized.items():
                    st.markdown(f'<div class="category-label">{category}</div>', unsafe_allow_html=True)
                    st.markdown(render_skill_tags(set(skills_list), "skill-tag-neutral"), unsafe_allow_html=True)

        with skills_right:
            # Missing skills
            st.markdown(f"""
            <div class="glass-card">
                <div class="section-header">
                    <div class="section-header-text">❌ Skills to Acquire</div>
                    <span class="section-count-badge">{len(missing_skills)}</span>
                </div>
                {render_skill_tags(missing_skills, "skill-tag-missing")}
            </div>
            """, unsafe_allow_html=True)

            # JD skills (all)
            with st.expander(f"📋 All Job Description Skills ({len(job_skills)})"):
                jd_categorized = categorize_skills(job_skills)
                for category, skills_list in jd_categorized.items():
                    st.markdown(f'<div class="category-label">{category}</div>', unsafe_allow_html=True)
                    st.markdown(render_skill_tags(set(skills_list), "skill-tag-neutral"), unsafe_allow_html=True)

        # ── Row 3: Improvement Suggestions ───────────────────────────────────
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="section-header" style="margin-bottom:0.75rem;">
            <div class="section-header-text">💡 Resume Improvement Suggestions</div>
            <span class="section-count-badge">{len(suggestions)}</span>
        </div>
        """, unsafe_allow_html=True)

        # Sort by priority: High → Medium → Low
        priority_order = {"High": 0, "Medium": 1, "Low": 2}
        sorted_suggestions = sorted(
            suggestions,
            key=lambda s: priority_order.get(s.get("priority", "Low"), 3)
        )

        sug_col1, sug_col2 = st.columns(2, gap="large")
        for i, sug in enumerate(sorted_suggestions):
            with (sug_col1 if i % 2 == 0 else sug_col2):
                render_suggestion(sug)

        # ── Row 4: Extracted Resume Text Preview ─────────────────────────────
        with st.expander("🔎 View Extracted Resume Text"):
            st.markdown(
                f'<div class="resume-preview">{resume_text[:3000]}{"..." if len(resume_text) > 3000 else ""}</div>',
                unsafe_allow_html=True
            )
            st.caption(f"Showing first 3,000 characters. Total extracted: {len(resume_text):,} characters.")

        # ── Footer ────────────────────────────────────────────────────────────
        st.markdown("""
        <div class="app-footer">
            Built with <strong style="color:#6366F1">Sentence Transformers</strong> · 
            <strong style="color:#8B5CF6">all-MiniLM-L6-v2</strong> · 
            <strong style="color:#A78BFA">Streamlit</strong><br>
            <span style="color:#1E293B; margin-top:0.25rem; display:block;">
                Portfolio project · Amazon ML Summer School
            </span>
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Empty State ──────────────────────────────────────────────────────
        st.markdown("""
        <div style="text-align:center; padding:3rem 1rem; color:#1E293B;">
            <div style="font-size:3rem; margin-bottom:1rem;">🎯</div>
            <div style="font-size:0.9rem; color:#334155;">
                Upload your resume and paste a job description above, then click <strong style="color:#6366F1">Analyze Match</strong>.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ── How It Works ─────────────────────────────────────────────────────
        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align:center; font-family:'Space Grotesk',sans-serif; font-size:0.75rem; 
             font-weight:600; letter-spacing:0.12em; text-transform:uppercase; color:#334155; 
             margin-bottom:1.5rem;">How It Works</div>
        """, unsafe_allow_html=True)

        how_cols = st.columns(4, gap="medium")
        steps = [
            ("📤", "Upload", "Drop your resume PDF. Text is extracted automatically using PyPDF2."),
            ("🧠", "Embed", "Both texts are encoded into 384-dimensional vectors using all-MiniLM-L6-v2."),
            ("📐", "Match", "Cosine similarity measures the semantic angle between the two embeddings."),
            ("📊", "Insights", "Skills gap analysis and tailored suggestions help you improve your application."),
        ]
        for col, (icon, title, desc) in zip(how_cols, steps):
            with col:
                st.markdown(f"""
                <div class="glass-card" style="text-align:center; padding:1.5rem 1.25rem;">
                    <div style="font-size:2rem; margin-bottom:0.6rem;">{icon}</div>
                    <div style="font-family:'Space Grotesk',sans-serif; font-weight:600; 
                         color:#E2E8F0; font-size:0.9rem; margin-bottom:0.5rem;">{title}</div>
                    <div style="font-size:0.78rem; color:#475569; line-height:1.6;">{desc}</div>
                </div>
                """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

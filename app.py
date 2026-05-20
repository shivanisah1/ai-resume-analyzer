"""
AI Resume Analyzer — Streamlit application
Python | NLP | Scikit-learn | Pandas | Prompt Engineering
"""

from pathlib import Path

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

from src.analytics import match_breakdown, skills_comparison
from src.nlp_analyzer import (
    ats_score,
    extract_skills,
    keyword_overlap,
    resume_metrics,
    semantic_match_score,
    skill_gap,
    collect_skills_flat,
)
from src.prompt_engine import analyze_resume
from src.resume_parser import extract_text

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1e3a5f; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.2rem; border-radius: 12px; color: white; text-align: center;
    }
    .stMetric > label { font-size: 0.9rem !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def run_analysis(resume_text: str, job_text: str) -> dict:
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)
    gap = skill_gap(
        collect_skills_flat(resume_skills),
        collect_skills_flat(job_skills),
    )
    match = semantic_match_score(resume_text, job_text)
    ats = ats_score(resume_text, job_text)
    metrics = {
        "match_score": match,
        "skill_gap": gap,
        "ats": ats,
        "resume_skills": resume_skills,
        "job_skills": job_skills,
    }
    ai = analyze_resume(resume_text, job_text, metrics)
    return {**metrics, "ai": ai, "keywords": keyword_overlap(resume_text, job_text)}


def gauge_chart(value: float, title: str, color: str = "#667eea") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 40], "color": "#ffebee"},
                {"range": [40, 70], "color": "#fff8e1"},
                {"range": [70, 100], "color": "#e8f5e9"},
            ],
        },
    ))
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def main():
    st.markdown('<p class="main-header">📄 AI Resume Analyzer</p>', unsafe_allow_html=True)
    st.caption("NLP · Scikit-learn · Pandas · Prompt Engineering · Streamlit")

    with st.sidebar:
        st.header("⚙️ Settings")
        st.divider()
        st.markdown("**Supported formats**")
        st.markdown("PDF · DOCX · TXT")
        st.divider()
        st.markdown("**Stack**")
        st.code("Python\nStreamlit\nscikit-learn\npandas\nnltk", language=None)

    col_upload, col_job = st.columns(2)

    with col_upload:
        st.subheader("1. Upload resume")
        resume_file = st.file_uploader(
            "Resume file",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )
        resume_paste = st.text_area(
            "Or paste resume text",
            height=180,
            placeholder="Paste your resume here if you don't have a file...",
        )

    with col_job:
        st.subheader("2. Job description")
        job_text = st.text_area(
            "Paste the job posting",
            height=280,
            placeholder="Paste the full job description here...",
        )

    analyze_btn = st.button("🚀 Analyze Resume", type="primary", use_container_width=True)

    if not analyze_btn:
        st.info("Upload a resume and paste a job description, then click **Analyze Resume**.")
        with st.expander("📋 Sample job description"):
            sample_path = BASE_DIR / "sample_data" / "sample_job.txt"
            st.markdown(sample_path.read_text(encoding="utf-8"))
        return

    resume_text = ""
    if resume_file:
        try:
            resume_text = extract_text(resume_file)
        except Exception as e:
            st.error(f"Could not read file: {e}")
            return
    elif resume_paste.strip():
        resume_text = resume_paste.strip()
    else:
        st.warning("Please upload a resume or paste resume text.")
        return

    if not job_text.strip():
        st.warning("Please paste a job description.")
        return

    with st.spinner("Running NLP pipeline and AI analysis..."):
        result = run_analysis(resume_text, job_text)

    ai = result["ai"]
    ats = result["ats"]
    gap = result["skill_gap"]
    match = result["match_score"]

    st.success(
        f"Analysis complete · Mode: **{'GPT (LLM)' if ai.get('mode') == 'llm' else 'Smart rules + NLP'}**"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Match score", f"{match}%")
    m2.metric("ATS score", f"{ats['overall']}%")
    m3.metric("Skill coverage", f"{gap['coverage_pct']}%")
    m4.metric("AI rating", f"{ai.get('overall_rating', '—')}/10")

    g1, g2, g3 = st.columns(3)
    with g1:
        st.plotly_chart(gauge_chart(match, "Semantic Match"), use_container_width=True)
    with g2:
        st.plotly_chart(gauge_chart(ats["overall"], "ATS Readiness", "#764ba2"), use_container_width=True)
    with g3:
        st.plotly_chart(gauge_chart(gap["coverage_pct"], "Skill Coverage", "#11998e"), use_container_width=True)

    tab_ai, tab_skills, tab_keywords, tab_ats, tab_raw = st.tabs([
        "🤖 AI Insights",
        "🛠️ Skills",
        "🔑 Keywords",
        "📊 ATS Breakdown",
        "📝 Resume text",
    ])

    with tab_ai:
        st.subheader("Executive summary")
        st.write(ai.get("summary", ""))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Strengths**")
            for s in ai.get("strengths", []):
                st.markdown(f"- {s}")
        with c2:
            st.markdown("**⚠️ Weaknesses**")
            for w in ai.get("weaknesses", []):
                st.markdown(f"- {w}")

        st.markdown("**💡 Improvements**")
        for imp in ai.get("improvements", []):
            st.markdown(f"- {imp}")

        st.markdown("**🎯 Suggested keywords**")
        st.write(", ".join(ai.get("keyword_suggestions", [])))

        st.markdown("**🎤 Interview focus areas**")
        st.write(", ".join(ai.get("interview_focus", [])))

        if ai.get("mode") == "rule_based":
            st.caption(
                "Tip: Add OPENAI_API_KEY to `.env` for GPT-powered analysis using the same prompt templates."
            )

    with tab_skills:
        comp = skills_comparison(result["resume_skills"], result["job_skills"])
        if not comp.empty:
            fig = px.bar(
                comp,
                x="category",
                y=["resume_count", "job_count", "overlap"],
                barmode="group",
                title="Skills by category",
                labels={"value": "count", "variable": "source"},
            )
            st.plotly_chart(fig, use_container_width=True)

        sk1, sk2, sk3 = st.columns(3)
        with sk1:
            st.markdown("**Matched**")
            st.write(", ".join(gap["matched"]) or "—")
        with sk2:
            st.markdown("**Missing (add these)**")
            st.write(", ".join(gap["missing"]) or "—")
        with sk3:
            st.markdown("**Extra on resume**")
            st.write(", ".join(gap["extra"]) or "—")

        df_skills = resume_metrics(resume_text)
        if not df_skills.empty:
            st.dataframe(df_skills, use_container_width=True, hide_index=True)

    with tab_keywords:
        kw = result["keywords"]
        if not kw.empty:
            colors = kw["in_resume"].map({True: "#11998e", False: "#e53935"})
            fig = px.bar(
                kw.head(20),
                x="keyword",
                y="job_frequency",
                color=kw["in_resume"].astype(str),
                title="Top job keywords vs resume",
                labels={"in_resume": "in resume"},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(kw, use_container_width=True, hide_index=True)

    with tab_ats:
        breakdown = match_breakdown(ats)
        fig = px.pie(breakdown, values="score", names="component", title="Score components")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Sections detected**")
        for section, found in ats["sections_found"].items():
            st.markdown(f"- {section}: {'✅' if found else '❌'}")
        st.metric("Word count", ats["word_count"])

    with tab_raw:
        st.text_area("Extracted resume", resume_text, height=400)


if __name__ == "__main__":
    main()

"""Pandas aggregations and chart-ready data for Streamlit."""

import pandas as pd


def match_breakdown(ats: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"component": "Sections", "score": ats.get("section_score", 0)},
        {"component": "Skill coverage", "score": ats.get("skill_coverage", 0)},
        {"component": "Semantic match", "score": ats.get("semantic_match", 0)},
    ])


def skills_comparison(resume_skills: dict, job_skills: dict) -> pd.DataFrame:
    rows = []
    all_cats = set(resume_skills) | set(job_skills)
    for cat in sorted(all_cats):
        r = set(resume_skills.get(cat, []))
        j = set(job_skills.get(cat, []))
        rows.append({
            "category": cat,
            "resume_count": len(r),
            "job_count": len(j),
            "overlap": len(r & j),
        })
    return pd.DataFrame(rows)

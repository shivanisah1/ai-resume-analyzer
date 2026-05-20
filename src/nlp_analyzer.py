"""NLP and ML analysis: TF-IDF, cosine similarity, skill extraction."""

import re
from collections import Counter

import nltk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.skills_db import ALL_SKILLS, SECTION_KEYWORDS, SKILL_CATEGORIES

_nltk_ready = False


def _ensure_nltk():
    global _nltk_ready
    if _nltk_ready:
        return
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(pkg, quiet=True)
    _nltk_ready = True


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s+#.+]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    _ensure_nltk()
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    stops = set(stopwords.words("english"))
    tokens = word_tokenize(normalize_text(text))
    return [t for t in tokens if t not in stops and len(t) > 1 and not t.isdigit()]


def extract_skills(text: str) -> dict[str, list[str]]:
    lower = normalize_text(text)
    found: dict[str, list[str]] = {}
    for category, skills in SKILL_CATEGORIES.items():
        matched = [s for s in skills if s in lower]
        if matched:
            found[category] = sorted(matched)
    return found


def skill_gap(resume_skills: set[str], job_skills: set[str]) -> dict:
    matched = resume_skills & job_skills
    missing = job_skills - resume_skills
    extra = resume_skills - job_skills
    coverage = (len(matched) / len(job_skills) * 100) if job_skills else 0.0
    return {
        "matched": sorted(matched),
        "missing": sorted(missing),
        "extra": sorted(extra),
        "coverage_pct": round(coverage, 1),
    }


def collect_skills_flat(skills_dict: dict[str, list[str]]) -> set[str]:
    return {s.lower() for skills in skills_dict.values() for s in skills}


def semantic_match_score(resume: str, job: str) -> float:
    """Cosine similarity of TF-IDF vectors (0–100)."""
    if not resume.strip() or not job.strip():
        return 0.0
    vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )
    matrix = vec.fit_transform([resume, job])
    sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
    return round(float(sim) * 100, 1)


def keyword_overlap(resume: str, job: str, top_n: int = 25) -> pd.DataFrame:
    r_tokens = set(tokenize(resume))
    j_tokens = set(tokenize(job))
    job_freq = Counter(tokenize(job))
    shared = r_tokens & j_tokens
    rows = []
    for word in sorted(shared, key=lambda w: -job_freq[w])[:top_n]:
        rows.append({
            "keyword": word,
            "job_frequency": job_freq[word],
            "in_resume": True,
        })
    for word in sorted(j_tokens - r_tokens, key=lambda w: -job_freq[w])[:top_n]:
        if len(rows) >= top_n * 2:
            break
        rows.append({
            "keyword": word,
            "job_frequency": job_freq[word],
            "in_resume": False,
        })
    return pd.DataFrame(rows)


def detect_sections(text: str) -> dict[str, bool]:
    lower = text.lower()
    return {
        section: any(kw in lower for kw in keywords)
        for section, keywords in SECTION_KEYWORDS.items()
    }


def ats_score(resume: str, job: str) -> dict:
    """Heuristic ATS-readiness score."""
    sections = detect_sections(resume)
    skills = extract_skills(resume)
    match = semantic_match_score(resume, job)
    gap = skill_gap(collect_skills_flat(skills), collect_skills_flat(extract_skills(job)))

    section_pts = sum(sections.values()) / len(sections) * 25
    skill_pts = min(gap["coverage_pct"], 100) * 0.35
    match_pts = match * 0.35
    length = len(resume.split())
    length_pts = 5 if 300 <= length <= 1200 else (2 if length > 100 else 0)

    total = round(min(section_pts + skill_pts + match_pts + length_pts, 100), 1)
    return {
        "overall": total,
        "section_score": round(section_pts, 1),
        "skill_coverage": gap["coverage_pct"],
        "semantic_match": match,
        "sections_found": sections,
        "word_count": length,
    }


def resume_metrics(resume: str) -> pd.DataFrame:
    skills = extract_skills(resume)
    rows = [{"category": cat, "skill": s} for cat, lst in skills.items() for s in lst]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["category", "skill"])

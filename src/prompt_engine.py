"""Prompt templates and LLM-powered analysis (OpenAI optional)."""

import json
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are an expert career coach and technical recruiter with deep knowledge of ATS systems, NLP-based hiring tools, and software engineering roles. Analyze resumes objectively. Be specific, actionable, and concise. Use bullet points where helpful."""

ANALYSIS_USER_TEMPLATE = """Analyze this resume against the job description.

## Job Description
{job_description}

## Resume
{resume_text}

## Pre-computed NLP Metrics (use these; do not invent numbers)
- Semantic match (TF-IDF cosine): {match_score}%
- Skill coverage vs job: {skill_coverage}%
- Matched skills: {matched_skills}
- Missing skills: {missing_skills}
- ATS heuristic score: {ats_score}%
- Sections detected: {sections}

Respond in this exact JSON structure:
{{
  "overall_rating": <1-10 integer>,
  "summary": "<2-3 sentences>",
  "strengths": ["<strength>", ...],
  "weaknesses": ["<weakness>", ...],
  "improvements": ["<actionable tip>", ...],
  "keyword_suggestions": ["<keyword to add>", ...],
  "interview_focus": ["<topic>", ...]
}}"""


def build_analysis_prompt(
    resume: str,
    job: str,
    metrics: dict[str, Any],
) -> str:
    gap = metrics.get("skill_gap", {})
    ats = metrics.get("ats", {})
    return ANALYSIS_USER_TEMPLATE.format(
        job_description=job[:4000],
        resume_text=resume[:6000],
        match_score=metrics.get("match_score", 0),
        skill_coverage=gap.get("coverage_pct", 0),
        matched_skills=", ".join(gap.get("matched", [])[:15]) or "none",
        missing_skills=", ".join(gap.get("missing", [])[:15]) or "none",
        ats_score=ats.get("overall", 0),
        sections=json.dumps(ats.get("sections_found", {})),
    )


def call_llm(prompt: str) -> dict | None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.startswith("your_"):
        return None

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception:
        return None


def rule_based_analysis(metrics: dict[str, Any]) -> dict:
    """Structured analysis when no API key — still demonstrates prompt output shape."""
    match = metrics.get("match_score", 0)
    gap = metrics.get("skill_gap", {})
    ats = metrics.get("ats", {})
    coverage = gap.get("coverage_pct", 0)
    missing = gap.get("missing", [])
    matched = gap.get("matched", [])

    rating = min(10, max(1, int((match * 0.4 + coverage * 0.4 + ats.get("overall", 0) * 0.2) / 10)))

    strengths = []
    if matched:
        strengths.append(f"Strong alignment on: {', '.join(matched[:5])}.")
    if match >= 60:
        strengths.append(f"High semantic similarity ({match}%) with the job description.")
    if not strengths:
        strengths.append("Resume provides a baseline profile to refine for this role.")

    weaknesses = []
    if missing:
        weaknesses.append(f"Missing job-relevant skills: {', '.join(missing[:6])}.")
    if match < 40:
        weaknesses.append("Low textual overlap with the job posting — tailor bullet points.")
    sections = ats.get("sections_found", {})
    for name, found in sections.items():
        if not found and name in ("experience", "skills", "education"):
            weaknesses.append(f"Consider adding a clear '{name}' section for ATS parsers.")

    improvements = [
        "Mirror exact phrases from the job description in your experience bullets.",
        "Quantify impact (%, $, time saved) in at least 3 bullet points.",
        "Place the most relevant skills in a dedicated Skills section near the top.",
    ]
    if missing:
        improvements.insert(0, f"Add projects or coursework demonstrating: {', '.join(missing[:4])}.")

    keywords = missing[:8] if missing else ["agile", "collaboration", "problem-solving"]

    return {
        "overall_rating": rating,
        "summary": (
            f"Your resume scores {match}% semantic match and {coverage}% skill coverage "
            f"against this role (ATS heuristic: {ats.get('overall', 0)}%). "
            + ("Focus on closing skill gaps and aligning language with the posting."
               if coverage < 50 else "Good foundation — polish wording and metrics for stronger impact.")
        ),
        "strengths": strengths[:5],
        "weaknesses": weaknesses[:5],
        "improvements": improvements[:6],
        "keyword_suggestions": keywords,
        "interview_focus": (matched[:3] + missing[:2]) or ["behavioral questions", "technical stack"],
        "mode": "rule_based",
    }


def analyze_resume(resume: str, job: str, metrics: dict[str, Any]) -> dict:
    prompt = build_analysis_prompt(resume, job, metrics)
    llm_result = call_llm(prompt)
    if llm_result:
        llm_result["mode"] = "llm"
        return llm_result
    result = rule_based_analysis(metrics)
    result["_prompt_preview"] = prompt[:500] + "..."
    return result

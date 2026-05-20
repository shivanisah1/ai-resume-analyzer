"""Curated skill keywords for extraction and gap analysis."""

SKILL_CATEGORIES = {
    "Programming": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
        "ruby", "php", "swift", "kotlin", "scala", "r", "matlab",
    ],
    "Web & Frontend": [
        "react", "angular", "vue", "html", "css", "tailwind", "bootstrap",
        "next.js", "node.js", "express", "django", "flask", "fastapi",
    ],
    "Data & ML": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
        "data analysis", "data science", "statistics", "sql", "tableau", "power bi",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd", "jenkins",
        "terraform", "linux", "git", "github actions",
    ],
    "Databases": [
        "mysql", "postgresql", "mongodb", "redis", "sqlite", "elasticsearch",
        "dynamodb", "firebase",
    ],
    "AI & LLM": [
        "llm", "gpt", "openai", "langchain", "prompt engineering", "rag",
        "transformers", "hugging face", "fine-tuning", "embeddings",
    ],
    "Soft Skills": [
        "leadership", "communication", "teamwork", "problem solving",
        "project management", "agile", "scrum", "collaboration",
    ],
}

SECTION_KEYWORDS = {
    "experience": ["experience", "work history", "employment", "professional experience"],
    "education": ["education", "academic", "degree", "university", "college"],
    "skills": ["skills", "technical skills", "core competencies", "expertise"],
    "projects": ["projects", "portfolio", "personal projects"],
    "certifications": ["certifications", "certificates", "licenses"],
    "summary": ["summary", "objective", "profile", "about me"],
}

ALL_SKILLS = {s.lower() for skills in SKILL_CATEGORIES.values() for s in skills}

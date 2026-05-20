# AI Resume Analyzer

Portfolio-grade project demonstrating **Python**, **NLP**, **Scikit-learn**, **Pandas**, **Analytics**, and **Prompt Engineering** with an optional **LLM** integration.

![Stack](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![ML](https://img.shields.io/badge/ML-scikit--learn-orange)

## Features

| Feature | Technology |
|---------|------------|
| Resume upload (PDF/DOCX/TXT) | `pypdf`, `python-docx` |
| Job–resume semantic match | TF-IDF + cosine similarity (`scikit-learn`) |
| Skill extraction & gap analysis | NLP + curated skill database |
| ATS readiness score | Heuristic scoring + section detection |
| Keyword overlap analytics | `pandas` + `nltk` |
| AI career insights | Prompt templates + optional **OpenAI GPT** |
| Interactive dashboard | **Streamlit** + Plotly charts |

## Quick start

### 1. Create virtual environment

```bash
cd ai-resume-analyzer
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

### 4. (Optional) Enable GPT analysis

Copy `.env.example` to `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

Without an API key, the app uses the same prompt structure with a smart **rule-based** analyzer powered by NLP metrics.

## Project structure

```
ai-resume-analyzer/
├── app.py                 # Streamlit UI
├── requirements.txt
├── .env.example
├── src/
│   ├── resume_parser.py   # PDF/DOCX/TXT extraction
│   ├── nlp_analyzer.py    # TF-IDF, skills, ATS scoring
│   ├── prompt_engine.py   # LLM prompts + analysis
│   ├── skills_db.py       # Skill keyword database
│   └── analytics.py       # Pandas aggregations
└── sample_data/
    ├── sample_job.txt
    └── sample_resume.txt
```

## How to demo (for recruiters)

1. Paste `sample_data/sample_job.txt` as the job description.
2. Paste `sample_data/sample_resume.txt` as resume text (or upload your own PDF).
3. Click **Analyze Resume** and walk through:
   - Match / ATS / Skill coverage gauges
   - AI Insights tab (strengths, gaps, improvements)
   - Skills & Keywords analytics

## Skills demonstrated

- **NLP**: tokenization, stopwords, keyword extraction
- **ML**: `TfidfVectorizer`, `cosine_similarity`
- **Analytics**: Pandas DataFrames, Plotly visualizations
- **Prompt Engineering**: structured system/user prompts with injected NLP metrics
- **LLM integration**: optional OpenAI JSON-mode responses

## License

MIT — use freely for portfolio and learning.

"""Extract plain text from resume files (PDF, DOCX, TXT)."""

from io import BytesIO


def extract_text(uploaded_file) -> str:
    """Return resume text from a Streamlit UploadedFile."""
    name = (uploaded_file.name or "").lower()
    raw = uploaded_file.read()
    uploaded_file.seek(0)

    if name.endswith(".pdf"):
        return _from_pdf(raw)
    if name.endswith(".docx"):
        return _from_docx(raw)
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="replace")
    raise ValueError("Unsupported format. Use PDF, DOCX, or TXT.")


def _from_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def _from_docx(data: bytes) -> str:
    from docx import Document

    doc = Document(BytesIO(data))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()

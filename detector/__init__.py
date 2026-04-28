"""
File reading utilities.
Supports plain text, PDF, and Word documents.
"""

import io
import re
import pypdf
from docx import Document


def remove_bibliography(text: str) -> str:
    """
    Remove bibliography/references section from the end of text.
    Looks for common headings like References, Bibliography, Works Cited.
    Everything after that heading is stripped.
    """
    pattern = r'\n\s*(references|bibliography|works cited|sources|reference list)\s*\n'
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return text[:match.start()].strip()
    return text


def remove_quotations(text: str) -> str:
    """
    Remove quoted passages from text.
    Removes:
    - "quoted text" (double quotes)
    - 'quoted text' (single quotes, 4+ words to avoid apostrophes)
    - Block quotes (lines starting with >)
    - Indented block quotes (4+ spaces or tab at line start)
    """
    # Remove double-quoted passages
    text = re.sub(r'"[^"]{20,500}"', '', text)

    # Remove single-quoted passages (only long ones to preserve apostrophes)
    text = re.sub(r"'[^']{30,500}'", '', text)

    # Remove block quotes (markdown style)
    text = re.sub(r'^>.*$', '', text, flags=re.MULTILINE)

    # Remove heavily indented lines (block quotes in Word docs)
    text = re.sub(r'^[ \t]{4,}.*$', '', text, flags=re.MULTILINE)

    # Clean up extra blank lines left behind
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def extract_text(uploaded_file) -> str:
    """
    Extract text from a Streamlit uploaded file object.
    Supports .txt, .pdf, .docx
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    elif filename.endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(uploaded_file.read()))
        return "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    elif filename.endswith(".docx"):
        doc = Document(io.BytesIO(uploaded_file.read()))
        return "\n".join(para.text for para in doc.paragraphs)

    else:
        return ""
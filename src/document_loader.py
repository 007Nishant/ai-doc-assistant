"""
document_loader.py
------------------
Loads PDF, DOCX, Markdown, and plain-text files and returns a list of
page/section dicts: {"text": str, "source": str, "page": int}
"""

import os
from pathlib import Path
from typing import List, Dict, Any


def load_document(file_path: str) -> List[Dict[str, Any]]:
    """Dispatch to the correct loader based on file extension."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _load_pdf(file_path)
    elif ext == ".docx":
        return _load_docx(file_path)
    elif ext in (".md", ".markdown"):
        return _load_text(file_path)
    elif ext == ".txt":
        return _load_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def _load_pdf(file_path: str) -> List[Dict[str, Any]]:
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ImportError("PyMuPDF is required to load PDF files. Run: pip install PyMuPDF") from e

    pages: List[Dict[str, Any]] = []
    with fitz.open(file_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "text": text,
                    "source": os.path.basename(file_path),
                    "page": page_num,
                })
    return pages


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

def _load_docx(file_path: str) -> List[Dict[str, Any]]:
    try:
        from docx import Document
    except ImportError as e:
        raise ImportError("python-docx is required to load DOCX files. Run: pip install python-docx") from e

    doc = Document(file_path)
    full_text = "\n".join(para.text for para in doc.paragraphs if para.text.strip())
    if not full_text:
        return []
    return [{
        "text": full_text,
        "source": os.path.basename(file_path),
        "page": 1,
    }]


# ---------------------------------------------------------------------------
# Plain text / Markdown
# ---------------------------------------------------------------------------

def _load_text(file_path: str) -> List[Dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        content = fh.read().strip()
    if not content:
        return []
    return [{
        "text": content,
        "source": os.path.basename(file_path),
        "page": 1,
    }]


# ---------------------------------------------------------------------------
# Convenience: load from bytes (Streamlit UploadedFile)
# ---------------------------------------------------------------------------

def load_from_bytes(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    """Write uploaded bytes to a temp file, load it, then clean up."""
    import tempfile

    suffix = Path(filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        pages = load_document(tmp_path)
        # Replace the ugly temp filename with the original uploaded filename
        for page in pages:
            page["source"] = filename
        return pages
    finally:
        os.unlink(tmp_path)

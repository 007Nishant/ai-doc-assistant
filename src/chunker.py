"""
chunker.py
----------
Splits raw page dicts into smaller, overlapping text chunks suitable for
embedding and retrieval.

Chunk size  : 1000 characters
Overlap     : 200 characters
"""

from typing import List, Dict, Any


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def chunk_documents(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Takes the output of document_loader and returns a flat list of chunk dicts.
    Each chunk dict has the same keys as the input page plus a `chunk_id` field.
    """
    chunks: List[Dict[str, Any]] = []

    for page in pages:
        text: str = page["text"]
        source: str = page["source"]
        page_num: int = page["page"]

        page_chunks = _split_text(text)
        for idx, chunk_text in enumerate(page_chunks):
            chunks.append({
                "text": chunk_text,
                "source": source,
                "page": page_num,
                "chunk_id": f"{source}__p{page_num}__c{idx}",
            })

    return chunks


def _split_text(text: str) -> List[str]:
    """
    Sliding-window character splitter.
    Returns at least one chunk even for very short texts.
    """
    if len(text) <= CHUNK_SIZE:
        return [text.strip()] if text.strip() else []

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks

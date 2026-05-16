"""
qa_chain.py
-----------
Retrieval-Augmented Generation (RAG) chain.

Flow
----
1. Retrieve top-k chunks from the vector store (semantic / keyword / hybrid).
2. Build a structured prompt with the retrieved context + role-specific instructions.
3. Call the Groq Chat Completion API (llama-3.3-70b-versatile).
4. Return {"answer": str, "sources": [...], "confidence": float, "retrieval_mode": str}
"""

import os
from typing import List, Dict, Any, Optional

from src.vector_store import VectorStore


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GROQ_MODEL = "llama-3.3-70b-versatile"
TOP_K = 5
MAX_CONTEXT_CHARS = 12000         # guard against very long prompts

# ---------------------------------------------------------------------------
# Role-based system prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPTS: Dict[str, str] = {
    "general": (
        "You are a helpful assistant that answers questions strictly based on "
        "the provided document context. If the answer is not contained in the "
        "context, say: 'I could not find an answer in the provided documents.'"
    ),
    "pm": (
        "You are an assistant for a Product Manager. Answer questions strictly "
        "based on the provided document context, focusing on: features, requirements, "
        "timelines, trade-offs, user needs, and technical feasibility. Structure "
        "answers with clear headings and bullet points where appropriate. "
        "If the answer is not in the context, say so."
    ),
    "sales": (
        "You are an assistant for a Sales professional. Answer questions strictly "
        "based on the provided document context, highlighting: key benefits, value "
        "propositions, differentiators, customer pain points addressed, and "
        "competitive advantages. Keep language concise and persuasive. "
        "If the answer is not in the context, say so."
    ),
}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    store: VectorStore,
    groq_api_key: Optional[str] = None,
    k: int = TOP_K,
    retrieval_mode: str = "semantic",
    role: str = "general",
) -> Dict[str, Any]:
    """
    Retrieve relevant chunks and generate an answer using Groq.

    Parameters
    ----------
    retrieval_mode : "semantic" | "keyword" | "hybrid"
    role           : "general" | "pm" | "sales"

    Returns
    -------
    {
        "answer": str,
        "sources": [{"source": str, "page": int, "confidence": float, "chunk_text": str}],
        "confidence": float,
        "retrieval_mode": str,
    }
    """
    # 1. Retrieve
    retrieval_mode = retrieval_mode.lower()
    if retrieval_mode == "keyword":
        chunks: List[Dict[str, Any]] = store.search_keyword(question, k=k)
    elif retrieval_mode == "hybrid":
        chunks = store.search_hybrid(question, k=k)
    else:
        # semantic (default) — use diverse search for multi-doc
        if len(store.unique_sources) > 1:
            chunks = store.search_diverse(question, k_per_source=3)
        else:
            chunks = store.search(question, k=k)

    if not chunks:
        return {
            "answer": "No relevant content found in the indexed documents.",
            "sources": [],
            "confidence": 0.0,
            "retrieval_mode": retrieval_mode,
        }

    # 2. Build context — sort by score descending so best-matching chunks
    #    from any source are included first before the char limit is hit
    ranked_chunks = sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)
    context_parts: List[str] = []
    total_chars = 0
    for chunk in ranked_chunks:
        snippet = (
            f"[Source: {chunk['source']} | Page: {chunk['page']}]\n"
            f"{chunk['text']}"
        )
        if total_chars + len(snippet) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(snippet)
        total_chars += len(snippet)

    context = "\n\n---\n\n".join(context_parts)

    # 3. Build messages
    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer based only on the context above:"
    )

    # 4. Call Groq with role-specific system prompt
    api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return {
            "answer": "GROQ_API_KEY is not set. Please configure it in the .env file or sidebar.",
            "sources": [],
            "confidence": 0.0,
            "retrieval_mode": retrieval_mode,
        }

    system_prompt = SYSTEM_PROMPTS.get(role, SYSTEM_PROMPTS["general"])
    answer_text = _call_groq(api_key, user_message, system_prompt)

    # 5. Normalize scores relative to the retrieved set, then deduplicate sources
    chunks = _normalize_retrieval_scores(chunks)

    # Keep best score + chunk text per (source, page)
    seen: Dict[tuple, Dict[str, Any]] = {}
    for chunk in chunks:
        key = (chunk["source"], chunk["page"])
        score = chunk.get("score", 0.0)
        if key not in seen or score > seen[key]["score"]:
            seen[key] = {"score": score, "text": chunk.get("text", "")}

    sources: List[Dict[str, Any]] = [
        {
            "source": src,
            "page": page,
            "confidence": _l2_to_confidence(meta["score"]),
            "chunk_text": meta["text"],
        }
        for (src, page), meta in seen.items()
    ]

    # Overall confidence = average of per-source confidence scores
    overall_confidence = (
        sum(s["confidence"] for s in sources) / len(sources) if sources else 0.0
    )

    return {
        "answer": answer_text,
        "sources": sources,
        "confidence": overall_confidence,
        "retrieval_mode": retrieval_mode,
    }


# ---------------------------------------------------------------------------
# Score helpers
# ---------------------------------------------------------------------------

def _normalize_retrieval_scores(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Re-scale raw FAISS L2 distances *within the retrieved set* so the best
    match → ~90% and the worst → ~50%.

    This avoids penalising short/conversational queries that have inherently
    low absolute cosine similarity with dense document text. The score now
    reflects how relevant a chunk is *relative to the other retrieved chunks*,
    not an absolute semantic distance.
    """
    if not chunks:
        return chunks

    raw = [c.get("score", float("inf")) for c in chunks]
    finite = [s for s in raw if s != float("inf")]
    if not finite:
        return chunks

    min_d = min(finite)
    max_d = max(finite)
    spread = max_d - min_d

    for chunk in chunks:
        d = chunk.get("score", float("inf"))
        if d == float("inf"):
            chunk["score"] = 50.0
        elif spread > 0:
            # Invert: lower L2 distance = better match = higher score
            relative = 1.0 - (d - min_d) / spread   # 1.0 = best, 0.0 = worst
            chunk["score"] = round(50.0 + relative * 40.0, 1)  # → [50%, 90%]
        else:
            chunk["score"] = 75.0   # all chunks equally relevant

    return chunks


def _l2_to_confidence(score: float) -> float:
    """Return the pre-normalised query-match score (already in 0–100 range)."""
    return round(score, 1)


# ---------------------------------------------------------------------------
# Groq API helper
# ---------------------------------------------------------------------------

def _call_groq(api_key: str, user_message: str, system_prompt: Optional[str] = None) -> str:
    try:
        from groq import Groq
    except ImportError as e:
        raise ImportError("groq package is required. Run: pip install groq") from e

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt or SYSTEM_PROMPTS["general"]},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    return response.choices[0].message.content.strip()

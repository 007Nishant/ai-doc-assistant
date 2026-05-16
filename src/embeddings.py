"""
embeddings.py
-------------
Wraps sentence-transformers to produce dense vector embeddings.
The model is cached across Streamlit reruns via @st.cache_resource so it
loads from disk only once per session.
"""

from typing import List
import numpy as np


MODEL_NAME = "all-MiniLM-L6-v2"


def _load_model():
    """Load (or return cached) SentenceTransformer model."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "sentence-transformers is required. Run: pip install sentence-transformers"
        ) from e
    return SentenceTransformer(MODEL_NAME)


# We keep a module-level singleton so the model survives across calls when
# running outside Streamlit (e.g. tests).
_model = None


def get_model():
    global _model
    if _model is None:
        _model = _load_model()
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Encode a list of strings into a float32 numpy array of shape (N, D).
    """
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Encode a single query string → shape (1, D) float32 array.
    """
    return embed_texts([query])

"""
vector_store.py
---------------
FAISS-backed vector store.

Responsibilities
----------------
* build(chunks)  – embed all chunks and create an IndexFlatL2 index
* save(path)     – persist index (.faiss) + metadata (.json) to disk
* load(path)     – restore from disk
* search(query, k=5) – embed the query and return top-k chunk dicts
"""

import json
import os
from typing import List, Dict, Any

import numpy as np

from src.embeddings import embed_texts, embed_query


INDEX_FILE = "index.faiss"
META_FILE = "metadata.json"


class VectorStore:
    def __init__(self):
        self._index = None          # faiss.Index
        self._metadata: List[Dict[str, Any]] = []
        self._dimension: int = 0
        self._bm25 = None           # BM25Okapi index
        self._bm25_corpus: List[List[str]] = []

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """Embed all chunks and populate the FAISS + BM25 indices."""
        try:
            import faiss
        except ImportError as e:
            raise ImportError("faiss-cpu is required. Run: pip install faiss-cpu") from e
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise ImportError("rank-bm25 is required. Run: pip install rank-bm25") from e

        if not chunks:
            raise ValueError("chunks list is empty – nothing to index.")

        texts = [c["text"] for c in chunks]
        embeddings: np.ndarray = embed_texts(texts)  # (N, D) float32

        self._dimension = embeddings.shape[1]
        self._index = faiss.IndexFlatL2(self._dimension)
        self._index.add(embeddings)

        # BM25 corpus — simple whitespace tokenisation
        self._bm25_corpus = [t.lower().split() for t in texts]
        self._bm25 = BM25Okapi(self._bm25_corpus)

        # Store metadata (everything except the raw text to keep it lean)
        self._metadata = [
            {
                "text": c["text"],
                "source": c["source"],
                "page": c["page"],
                "chunk_id": c.get("chunk_id", ""),
            }
            for c in chunks
        ]

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------

    def save(self, directory: str) -> None:
        """Save index + metadata to *directory*."""
        try:
            import faiss
        except ImportError as e:
            raise ImportError("faiss-cpu is required. Run: pip install faiss-cpu") from e

        if self._index is None:
            raise RuntimeError("Nothing to save – call build() first.")

        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self._index, os.path.join(directory, INDEX_FILE))
        with open(os.path.join(directory, META_FILE), "w", encoding="utf-8") as fh:
            json.dump(self._metadata, fh, ensure_ascii=False, indent=2)

    def load(self, directory: str) -> None:
        """Load index + metadata from *directory*."""
        try:
            import faiss
        except ImportError as e:
            raise ImportError("faiss-cpu is required. Run: pip install faiss-cpu") from e

        index_path = os.path.join(directory, INDEX_FILE)
        meta_path = os.path.join(directory, META_FILE)

        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata file not found at {meta_path}")

        self._index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as fh:
            self._metadata = json.load(fh)
        self._dimension = self._index.d

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k most similar chunks for *query*."""
        if self._index is None:
            raise RuntimeError("Index not built or loaded. Call build() or load() first.")

        query_vec = embed_query(query)  # (1, D)
        distances, indices = self._index.search(query_vec, k)

        results: List[Dict[str, Any]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:           # FAISS returns -1 when there are fewer than k results
                continue
            chunk = dict(self._metadata[idx])
            chunk["score"] = float(dist)
            results.append(chunk)

        return results

    def search_diverse(self, query: str, k_per_source: int = 3) -> List[Dict[str, Any]]:
        """Return top-k chunks *per unique source document*.

        Guarantees representation from every uploaded file, even if one
        document dominates the index by size.
        """
        if self._index is None:
            raise RuntimeError("Index not built or loaded. Call build() or load() first.")

        sources = self.unique_sources
        if len(sources) <= 1:
            # Only one doc – plain search is fine
            return self.search(query, k=k_per_source * 2)

        query_vec = embed_query(query)
        # Fetch enough candidates to cover all sources k_per_source times
        k_total = min(k_per_source * len(sources) * 4, self._index.ntotal)
        distances, indices = self._index.search(query_vec, k_total)

        # Collect up to k_per_source best chunks per source
        per_source: Dict[str, List[Dict[str, Any]]] = {s: [] for s in sources}
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self._metadata[idx])
            chunk["score"] = float(dist)
            src = chunk["source"]
            if src in per_source and len(per_source[src]) < k_per_source:
                per_source[src].append(chunk)

        # Interleave: 1st-best from each source, then 2nd-best, etc.
        results: List[Dict[str, Any]] = []
        max_len = max(len(v) for v in per_source.values()) if per_source else 0
        for i in range(max_len):
            for src in sources:
                if i < len(per_source[src]):
                    results.append(per_source[src][i])

        return results

    def search_keyword(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """BM25 keyword search — returns top-k chunks by term frequency."""
        if self._bm25 is None:
            raise RuntimeError("Index not built. Call build() first.")

        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)

        # Pair scores with metadata and sort descending
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        results: List[Dict[str, Any]] = []
        for idx, score in ranked:
            if score == 0:
                continue
            chunk = dict(self._metadata[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    def search_hybrid(self, query: str, k: int = 5, semantic_weight: float = 0.5) -> List[Dict[str, Any]]:
        """Hybrid search using Reciprocal Rank Fusion (RRF) of semantic + BM25 results.

        RRF formula: score(d) = Σ 1 / (k_rrf + rank(d))
        Combines rankings from both retrieval methods without needing to normalise scores.
        """
        if self._index is None or self._bm25 is None:
            raise RuntimeError("Index not built. Call build() first.")

        K_RRF = 60  # standard RRF constant
        candidate_k = min(k * 4, self._index.ntotal)

        # --- Semantic ranking ---
        query_vec = embed_query(query)
        distances, indices = self._index.search(query_vec, candidate_k)
        semantic_ranks: Dict[int, int] = {
            int(idx): rank
            for rank, idx in enumerate(indices[0])
            if idx != -1
        }

        # --- Keyword ranking ---
        tokens = query.lower().split()
        bm25_scores = self._bm25.get_scores(tokens)
        keyword_ranked = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
        keyword_ranks: Dict[int, int] = {idx: rank for rank, idx in enumerate(keyword_ranked)}

        # --- RRF fusion ---
        all_ids = set(semantic_ranks) | set(keyword_ranks)
        rrf_scores: Dict[int, float] = {}
        for idx in all_ids:
            sem_score = semantic_weight / (K_RRF + semantic_ranks.get(idx, candidate_k))
            kw_score = (1 - semantic_weight) / (K_RRF + keyword_ranks.get(idx, len(bm25_scores)))
            rrf_scores[idx] = sem_score + kw_score

        top_k = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:k]
        results: List[Dict[str, Any]] = []
        for idx in top_k:
            chunk = dict(self._metadata[idx])
            chunk["score"] = rrf_scores[idx]
            results.append(chunk)
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def unique_sources(self) -> List[str]:
        """Ordered list of unique source filenames present in the index."""
        seen: set = set()
        sources: List[str] = []
        for m in self._metadata:
            s = m["source"]
            if s not in seen:
                seen.add(s)
                sources.append(s)
        return sources

    @property
    def is_built(self) -> bool:
        return self._index is not None and self._index.ntotal > 0

    @property
    def total_chunks(self) -> int:
        return self._index.ntotal if self._index else 0


# Module-level singleton used by app.py
_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
